#include "boids.cuh"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <time.h>

static constexpr int BLOCK_SIZE = 256;
static constexpr float TWO_PI = 6.28318530718;
static constexpr float EPS = 1e-6;

// stałe na GPU — parametry boida per-gatunek
__constant__ BoidParams d_params[MAX_SPECIES];

// bufory podwójne, aby uniknąć wyścigów danych przy odczycie sąsiadów
static float* d_pos_x_next = nullptr;
static float* d_pos_y_next = nullptr;
static float* d_vel_x_next = nullptr;
static float* d_vel_y_next = nullptr;

// ogranicza długość wektora 2D do max_len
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

// bazowy model Boids O(N^2)
__global__ void boids_step_naive_kernel(const float* __restrict__ pos_x, const float* __restrict__ pos_y,
                                        const float* __restrict__ vel_x, const float* __restrict__ vel_y,
                                        const int* __restrict__ species, float* __restrict__ out_pos_x,
                                        float* __restrict__ out_pos_y, float* __restrict__ out_vel_x,
                                        float* __restrict__ out_vel_y, int N, float dt, float* __restrict__ vbo_ptr)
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
    float sep_r = r * 0.45f;
    float sep_r2 = sep_r * sep_r;

    float sep_x = 0, sep_y = 0;
    float ali_x = 0, ali_y = 0;
    float coh_x = 0, coh_y = 0;
    int sep_cnt = 0;
    int flock_cnt = 0;

    for (int j = 0; j < N; ++j) {
        if (j == i) {
            continue;
        }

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
            float w = (other_sp == sp) ? 1.0f : 1.3f;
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

    float ax = 0;
    float ay = 0;
    float fx = 0, fy = 0;

    if (sep_cnt > 0 && p.sep_weight > 0) {
        steer_towards(sep_x, sep_y, vx, vy, p.max_speed, p.max_force, fx, fy);
        ax += fx * p.sep_weight;
        ay += fy * p.sep_weight;
    }

    if (flock_cnt > 0) {
        float inv_cnt = 1.0f / (float)flock_cnt;

        if (p.ali_weight > 0) {
            steer_towards(ali_x * inv_cnt, ali_y * inv_cnt, vx, vy, p.max_speed, p.max_force, fx, fy);
            ax += fx * p.ali_weight;
            ay += fy * p.ali_weight;
        }

        if (p.coh_weight > 0) {
            float cx = coh_x * inv_cnt - px;
            float cy = coh_y * inv_cnt - py;
            steer_towards(cx, cy, vx, vy, p.max_speed, p.max_force, fx, fy);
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

    // Integracja prędkości z ograniczeniem [min_speed, max_speed]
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

    // bezpiecznik granic okna
    px += vx * dt;
    py += vy * dt;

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

    out_pos_x[i] = px;
    out_pos_y[i] = py;
    out_vel_x[i] = vx;
    out_vel_y[i] = vy;

    // zapisanie danych do VBO
    write_boid_triangle(vbo_ptr, i, px, py, vx, vy, sp);
}

void boids_init(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species, int N, int num_species)
{
    boids_cleanup();

    size_t bytes = (size_t)N * sizeof(float);
    gpuErrchk(cudaMalloc(&d_pos_x_next, bytes));
    gpuErrchk(cudaMalloc(&d_pos_y_next, bytes));
    gpuErrchk(cudaMalloc(&d_vel_x_next, bytes));
    gpuErrchk(cudaMalloc(&d_vel_y_next, bytes));

    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    unsigned long long seed = (unsigned long long)time(nullptr);

    boids_init_kernel<<<blocks, BLOCK_SIZE>>>(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, N, num_species, seed);
    gpuErrchk(cudaPeekAtLastError());
}

void boids_step(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species, int N, int num_species,
                const BoidParams* params, float dt, float* d_vbo_ptr)
{
    (void)num_species;

    gpuErrchk(cudaMemcpyToSymbol(d_params, params, MAX_SPECIES * sizeof(BoidParams)));

    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    boids_step_naive_kernel<<<blocks, BLOCK_SIZE>>>(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, d_pos_x_next,
                                                    d_pos_y_next, d_vel_x_next, d_vel_y_next, N, dt, d_vbo_ptr);
    gpuErrchk(cudaPeekAtLastError());

    size_t bytes = (size_t)N * sizeof(float);
    gpuErrchk(cudaMemcpy(d_pos_x, d_pos_x_next, bytes, cudaMemcpyDeviceToDevice));
    gpuErrchk(cudaMemcpy(d_pos_y, d_pos_y_next, bytes, cudaMemcpyDeviceToDevice));
    gpuErrchk(cudaMemcpy(d_vel_x, d_vel_x_next, bytes, cudaMemcpyDeviceToDevice));
    gpuErrchk(cudaMemcpy(d_vel_y, d_vel_y_next, bytes, cudaMemcpyDeviceToDevice));
}

void boids_cleanup()
{
    gpuWarn(cudaFree(d_pos_x_next));
    gpuWarn(cudaFree(d_pos_y_next));
    gpuWarn(cudaFree(d_vel_x_next));
    gpuWarn(cudaFree(d_vel_y_next));
    d_pos_x_next = nullptr;
    d_pos_y_next = nullptr;
    d_vel_x_next = nullptr;
    d_vel_y_next = nullptr;
}
