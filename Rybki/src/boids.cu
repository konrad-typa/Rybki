#include "boids.cuh"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <time.h>

static constexpr int BLOCK_SIZE = 256;
static constexpr float TWO_PI = 6.28318530718;
static constexpr float EPS = 1e-6;
static constexpr float MIN_CELL_SIZE = 16;
static constexpr int MAX_GRID_W = (WINDOW_W + (int)MIN_CELL_SIZE - 1) / (int)MIN_CELL_SIZE;
static constexpr int MAX_GRID_H = (WINDOW_H + (int)MIN_CELL_SIZE - 1) / (int)MIN_CELL_SIZE;
static constexpr int MAX_CELLS = MAX_GRID_W * MAX_GRID_H;

// stałe na GPU — parametry boida per-gatunek
__constant__ BoidParams d_params[MAX_SPECIES];

// bufory pomocnicze dla siatki sąsiedztwa i posortowanego SoA
static float* d_sorted_pos_x = nullptr;
static float* d_sorted_pos_y = nullptr;
static float* d_sorted_vel_x = nullptr;
static float* d_sorted_vel_y = nullptr;
static int* d_sorted_species = nullptr;
static int* d_grid_hash = nullptr;   // hash[i] = nr komórki, w której jest ryba z index[i]
static int* d_grid_index = nullptr;  // index[i] = oryginalny idx ryby na posortownej pozycji i
static int* d_cell_start = nullptr;  // start[cell] = indeks ryby, która zaczyna cell-tą komórkę
static int* d_cell_end = nullptr;    // end[cell] = indeks za ostatnia rybą w cell-tej komórce

// ogranicza długość wektora do max_len
__device__ inline void limit_vec(float& x, float& y, float max_len)
{
    float len2 = x * x + y * y;
    if (len2 > max_len * max_len && len2 > EPS) {
        float scale = max_len * rsqrtf(len2);
        x *= scale;
        y *= scale;
    }
}

// siła sterująca Reynoldsa: steer = limit(normalize(desired) * max_speed - vel, max_force)
__device__ inline void steer_towards(float desired_x, float desired_y, float vx, float vy, float max_speed,
                                     float max_force, float& out_x, float& out_y)
{
    float len2 = desired_x * desired_x + desired_y * desired_y;
    if (len2 <= EPS) {
        out_x = 0;
        out_y = 0;
        return;
    }
    float inv_len = rsqrtf(len2);
    out_x = desired_x * inv_len * max_speed - vx;
    out_y = desired_y * inv_len * max_speed - vy;
    limit_vec(out_x, out_y, max_force);
}

// zapisuje geometrię pojedynczej ryby do VBO
__device__ inline void write_boid_triangle(float* vbo, int idx, float px, float py, float vx, float vy, int species)
{
    // wektor jednostkowy kierunku ruchu
    float len2 = vx * vx + vy * vy;
    float fx = 1;
    float fy = 0;
    if (len2 > EPS) {
        float inv_len = rsqrtf(len2);
        fx = vx * inv_len;
        fy = vy * inv_len;
    }

    // Wektor prostopadły do kierunku ruchu (podstawa)
    float rx = -fy;
    float ry = fx;

    constexpr float L = 6;    // długość od środka do czubka
    constexpr float B = 3.6;  // długość do podstawy
    constexpr float W = 2.4;  // połowa szerokości podstawy

    float s = (float)species;
    int base = idx * 9;

    // wierzchołek 0: czubek
    vbo[base + 0] = px + fx * L;
    vbo[base + 1] = py + fy * L;
    vbo[base + 2] = s;

    // wierzchołek 1: lewy tył
    vbo[base + 3] = px - fx * B + rx * W;
    vbo[base + 4] = py - fy * B + ry * W;
    vbo[base + 5] = s;

    // wierzchołek 2: prawy tył
    vbo[base + 6] = px - fx * B - rx * W;
    vbo[base + 7] = py - fy * B - ry * W;
    vbo[base + 8] = s;
}

// inicjalizacja parametrów rybom
__global__ void boids_init_kernel(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species, int N,
                                  int num_species, unsigned long long seed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    curandStatePhilox4_32_10_t state;
    curand_init(seed, (unsigned long long)i, 0, &state);

    constexpr float margin = 60;
    float px = margin + curand_uniform(&state) * ((float)WINDOW_W - 2 * margin);
    float py = margin + curand_uniform(&state) * ((float)WINDOW_H - 2 * margin);

    float angle = curand_uniform(&state) * TWO_PI;
    float speed = 80 + curand_uniform(&state) * 80;

    d_pos_x[i] = px;
    d_pos_y[i] = py;
    d_vel_x[i] = cosf(angle) * speed;
    d_vel_y[i] = sinf(angle) * speed;
    d_species[i] = i % num_species;
}

// kernel obliczający numer komórki siatki dla każdej ryby
__global__ void calc_hash_kernel(const float* __restrict__ pos_x, const float* __restrict__ pos_y,
                                 int* __restrict__ grid_hash, int* __restrict__ grid_index, int N, float inv_cell_size,
                                 int grid_w, int grid_h)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    int cx = (int)(pos_x[i] * inv_cell_size);
    int cy = (int)(pos_y[i] * inv_cell_size);
    if (cx < 0)
        cx = 0;
    if (cx >= grid_w)
        cx = grid_w - 1;
    if (cy < 0)
        cy = 0;
    if (cy >= grid_h)
        cy = grid_h - 1;

    grid_hash[i] = cy * grid_w + cx;
    grid_index[i] = i;
}

// kernel porządkujący SoA wg posortowanych indeksów i wyznaczający granice [start, end) komórek
__global__ void reorder_and_find_bounds_kernel(const int* __restrict__ grid_hash, const int* __restrict__ grid_index,
                                               int* __restrict__ cell_start, int* __restrict__ cell_end,
                                               const float* __restrict__ pos_x, const float* __restrict__ pos_y,
                                               const float* __restrict__ vel_x, const float* __restrict__ vel_y,
                                               const int* __restrict__ species, float* __restrict__ sorted_pos_x,
                                               float* __restrict__ sorted_pos_y, float* __restrict__ sorted_vel_x,
                                               float* __restrict__ sorted_vel_y, int* __restrict__ sorted_species,
                                               int N)
{
    __shared__ int sh_hash[BLOCK_SIZE + 1];

    // zapisanie nr komórek do współdzielonej tablicy
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int hash = 0;
    if (i < N) {
        hash = grid_hash[i];
        sh_hash[threadIdx.x + 1] = hash;
        if (i > 0 && threadIdx.x == 0) {  // pierwsza komórka shared = ostatni wpis z poprzedniego bloku
            sh_hash[0] = grid_hash[i - 1];
        }
    }
    __syncthreads();

    if (i >= N) {
        return;
    }

    // znalezienie początków i końców komórek
    if (i == 0 || hash != sh_hash[threadIdx.x]) {
        cell_start[hash] = i;
        if (i > 0) {
            cell_end[sh_hash[threadIdx.x]] = i;
        }
    }
    if (i == N - 1) {
        cell_end[hash] = N;
    }

    // ustawienie SoA ryb zgodnie z d_grid_index
    int orig = grid_index[i];
    sorted_pos_x[i] = pos_x[orig];
    sorted_pos_y[i] = pos_y[orig];
    sorted_vel_x[i] = vel_x[orig];
    sorted_vel_y[i] = vel_y[orig];
    sorted_species[i] = species[orig];
}

// kernel liczący krok z przeszukiwaniem 3x3 sąsiednich komórek siatki
__global__ void boids_step_grid_kernel(const float* __restrict__ pos_x, const float* __restrict__ pos_y,
                                       const float* __restrict__ vel_x, const float* __restrict__ vel_y,
                                       const int* __restrict__ species, const int* __restrict__ cell_start,
                                       const int* __restrict__ cell_end, float* __restrict__ out_pos_x,
                                       float* __restrict__ out_pos_y, float* __restrict__ out_vel_x,
                                       float* __restrict__ out_vel_y, int* __restrict__ out_species, int N,
                                       float inv_cell_size, int grid_w, int grid_h, float dt,
                                       float* __restrict__ vbo_ptr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    float px = pos_x[i];
    float py = pos_y[i];
    float vx = vel_x[i];
    float vy = vel_y[i];
    int sp = species[i];

    const BoidParams p = d_params[sp];
    float r = p.perception_radius;
    float r2 = r * r;
    float sep_r = r * 0.45f;  // obszar separacji
    float sep_r2 = sep_r * sep_r;

    // obliczenie komórki w której jest ryba
    int cx = (int)(px * inv_cell_size);
    int cy = (int)(py * inv_cell_size);
    if (cx < 0)
        cx = 0;
    if (cx >= grid_w)
        cx = grid_w - 1;
    if (cy < 0)
        cy = 0;
    if (cy >= grid_h)
        cy = grid_h - 1;

    // granice komórek sąsiadów
    int min_nx = (cx > 0) ? (cx - 1) : 0;
    int max_nx = (cx < grid_w - 1) ? (cx + 1) : (grid_w - 1);
    int min_ny = (cy > 0) ? (cy - 1) : 0;
    int max_ny = (cy < grid_h - 1) ? (cy + 1) : (grid_h - 1);

    // akumulatory fizyki modelu boids
    float sep_x = 0, sep_y = 0;  // suma wektorów odpychających ryb w strefie separacji
    float ali_x = 0, ali_y = 0;  // suma wektorów prędkości sąsiadów
    float coh_x = 0, coh_y = 0;  // suma pozycji sąsiadów
    int sep_cnt = 0;             // licznik ryb w strefie separacji
    int flock_cnt = 0;           // liczba sąsiadów tego samego gatunku

    // pętla po sąiednich komórkach
    for (int ny = min_ny; ny <= max_ny; ++ny) {
        int row_offset = ny * grid_w;
        for (int nx = min_nx; nx <= max_nx; ++nx) {
            int cell = row_offset + nx;
            int start = cell_start[cell];
            if (start < 0) {
                continue;
            }
            int end = cell_end[cell];

            // pętla po rybach w komórce cell: [start, end)
            for (int j = start; j < end; ++j) {
                if (j == i) {
                    continue;
                }

                // odległość do sąsiada
                float ox = pos_x[j];
                float oy = pos_y[j];
                float dx = px - ox;
                float dy = py - oy;
                float dist2 = dx * dx + dy * dy;

                if (dist2 >= r2 || dist2 <= EPS) {
                    continue;
                }

                int other_sp = species[j];

                // separacja: międzygatunkowo
                if (dist2 < sep_r2) {
                    float w = (other_sp == sp) ? 1 : 1.3f;  // większe unikanie innych gatunków
                    float inv_d2 = w / dist2;
                    sep_x += dx * inv_d2;
                    sep_y += dy * inv_d2;
                    sep_cnt++;
                }

                // wyrównanie i spójność: wyłącznie ryby tego samego gatunku
                if (other_sp == sp) {
                    ali_x += vel_x[j];
                    ali_y += vel_y[j];
                    coh_x += ox;
                    coh_y += oy;
                    flock_cnt++;
                }
            }
        }
    }

    float ax = 0, ay = 0;  // wypadkowe przyśpieszenie
    float fx = 0, fy = 0;  // wektor siły sterującej

    // uwzględnienie separacji w nowym ruchu ryby
    if (sep_cnt > 0 && p.sep_weight > 0) {
        steer_towards(sep_x, sep_y, vx, vy, p.max_speed, p.max_force, fx, fy);
        ax += fx * p.sep_weight;
        ay += fy * p.sep_weight;
    }

    // uwzględnienie wyrównania i spójności w nowym ruchu ryby
    if (flock_cnt > 0) {
        float inv_cnt = 1 / (float)flock_cnt;

        if (p.ali_weight > 0) {
            steer_towards(ali_x * inv_cnt, ali_y * inv_cnt, vx, vy, p.max_speed, p.max_force, fx, fy);
            ax += fx * p.ali_weight;
            ay += fy * p.ali_weight;
        }

        if (p.coh_weight > 0) {
            float cx_off = coh_x * inv_cnt - px;
            float cy_off = coh_y * inv_cnt - py;
            steer_towards(cx_off, cy_off, vx, vy, p.max_speed, p.max_force, fx, fy);
            ax += fx * p.coh_weight;
            ay += fy * p.coh_weight;
        }
    }

    // zawracanie przy krawędziach okna
    constexpr float margin = 60;
    float turn = p.max_force * 2.5f;
    if (px < margin) {
        ax += turn * (1 - px / margin);
    } else if (px > (float)WINDOW_W - margin) {
        ax -= turn * (1 - ((float)WINDOW_W - px) / margin);
    }
    if (py < margin) {
        ay += turn * (1 - py / margin);
    } else if (py > (float)WINDOW_H - margin) {
        ay -= turn * (1 - ((float)WINDOW_H - py) / margin);
    }

    // integracja prędkości z krokiem czasowym i ograniczeniami min_speed, max_speed
    vx += ax * dt;
    vy += ay * dt;
    float speed2 = vx * vx + vy * vy;
    float min_speed = p.max_speed * 0.35f;
    if (speed2 > p.max_speed * p.max_speed) {
        float scale = p.max_speed * rsqrtf(speed2);
        vx *= scale;
        vy *= scale;
    } else if (speed2 < min_speed * min_speed && speed2 > EPS) {
        float scale = min_speed * rsqrtf(speed2);
        vx *= scale;
        vy *= scale;
    }

    // aktualizacja pozycji
    px += vx * dt;
    py += vy * dt;

    // bezpiecznik granic okna
    constexpr float pad = 4;
    if (px < pad) {
        px = pad;
        vx = fabsf(vx);
    } else if (px > (float)WINDOW_W - pad) {
        px = (float)WINDOW_W - pad;
        vx = -fabsf(vx);
    }
    if (py < pad) {
        py = pad;
        vy = fabsf(vy);
    } else if (py > (float)WINDOW_H - pad) {
        py = (float)WINDOW_H - pad;
        vy = -fabsf(vy);
    }

    // zapisanie nowego stanu ryby
    out_pos_x[i] = px;
    out_pos_y[i] = py;
    out_vel_x[i] = vx;
    out_vel_y[i] = vy;
    out_species[i] = sp;

    // zapisanie danych do VBO
    write_boid_triangle(vbo_ptr, i, px, py, vx, vy, sp);
}

// alokacja pamięci buforów obliczeniowych
void boids_init(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species, int N, int num_species)
{
    boids_cleanup();

    size_t float_bytes = (size_t)N * sizeof(float);
    size_t int_bytes = (size_t)N * sizeof(int);
    size_t cell_bytes = (size_t)MAX_CELLS * sizeof(int);

    gpuErrchk(cudaMalloc(&d_sorted_pos_x, float_bytes));
    gpuErrchk(cudaMalloc(&d_sorted_pos_y, float_bytes));
    gpuErrchk(cudaMalloc(&d_sorted_vel_x, float_bytes));
    gpuErrchk(cudaMalloc(&d_sorted_vel_y, float_bytes));
    gpuErrchk(cudaMalloc(&d_sorted_species, int_bytes));
    gpuErrchk(cudaMalloc(&d_grid_hash, int_bytes));
    gpuErrchk(cudaMalloc(&d_grid_index, int_bytes));
    gpuErrchk(cudaMalloc(&d_cell_start, cell_bytes));
    gpuErrchk(cudaMalloc(&d_cell_end, cell_bytes));

    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    unsigned long long seed = (unsigned long long)time(nullptr);

    boids_init_kernel<<<blocks, BLOCK_SIZE>>>(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, N, num_species, seed);
    gpuErrchk(cudaPeekAtLastError());
}

// krok czasowy programu
void boids_step(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species, int N, int num_species,
                const BoidParams* params, float dt, float* d_vbo_ptr)
{
    gpuErrchk(cudaMemcpyToSymbol(d_params, params, MAX_SPECIES * sizeof(BoidParams)));

    // rozmiar komórki = maksymalny promień widzenia spośród aktywnych gatunków
    float cell_size = MIN_CELL_SIZE;
    for (int s = 0; s < num_species; ++s) {
        if (params[s].perception_radius > cell_size) {
            cell_size = params[s].perception_radius;
        }
    }
    float inv_cell_size = 1 / cell_size;  // odwrotność, aby uzywać (wydajniejszego) mnozenia zamiast dzielenia
    int grid_w = (int)ceilf((float)WINDOW_W * inv_cell_size);
    int grid_h = (int)ceilf((float)WINDOW_H * inv_cell_size);
    int num_cells = grid_w * grid_h;

    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 1. przypisanie każdej ryby do komórki siatki
    calc_hash_kernel<<<blocks, BLOCK_SIZE>>>(d_pos_x, d_pos_y, d_grid_hash, d_grid_index, N, inv_cell_size, grid_w,
                                             grid_h);
    gpuErrchk(cudaPeekAtLastError());

    // 2. sortowanie ryb wg numeru komórki
    thrust::device_ptr<int> keys(d_grid_hash);
    thrust::device_ptr<int> vals(d_grid_index);
    thrust::sort_by_key(thrust::device, keys, keys + N, vals);
    gpuErrchk(cudaPeekAtLastError());

    // 3. wyzerowanie granic komórek (-1 = pusta komórka) i przestawienie obliczeniowych SoA
    gpuErrchk(cudaMemset(d_cell_start, 0xFF, (size_t)num_cells * sizeof(int)));
    reorder_and_find_bounds_kernel<<<blocks, BLOCK_SIZE>>>(
        d_grid_hash, d_grid_index, d_cell_start, d_cell_end, d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species,
        d_sorted_pos_x, d_sorted_pos_y, d_sorted_vel_x, d_sorted_vel_y, d_sorted_species, N);
    gpuErrchk(cudaPeekAtLastError());

    // 4. fizyka boids na siatce 3x3 i zapis wyniku bezpośrednio do tablic głównych i VBO
    boids_step_grid_kernel<<<blocks, BLOCK_SIZE>>>(
        d_sorted_pos_x, d_sorted_pos_y, d_sorted_vel_x, d_sorted_vel_y, d_sorted_species, d_cell_start, d_cell_end,
        d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, N, inv_cell_size, grid_w, grid_h, dt, d_vbo_ptr);
    gpuErrchk(cudaPeekAtLastError());
}

void boids_cleanup()
{
    gpuWarn(cudaFree(d_sorted_pos_x));
    gpuWarn(cudaFree(d_sorted_pos_y));
    gpuWarn(cudaFree(d_sorted_vel_x));
    gpuWarn(cudaFree(d_sorted_vel_y));
    gpuWarn(cudaFree(d_sorted_species));
    gpuWarn(cudaFree(d_grid_hash));
    gpuWarn(cudaFree(d_grid_index));
    gpuWarn(cudaFree(d_cell_start));
    gpuWarn(cudaFree(d_cell_end));
    d_sorted_pos_x = nullptr;
    d_sorted_pos_y = nullptr;
    d_sorted_vel_x = nullptr;
    d_sorted_vel_y = nullptr;
    d_sorted_species = nullptr;
    d_grid_hash = nullptr;
    d_grid_index = nullptr;
    d_cell_start = nullptr;
    d_cell_end = nullptr;
}
