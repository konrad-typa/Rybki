#include "boids.cuh"
#include "cuda_utils.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <time.h>

static constexpr int BLOCK_SIZE = 256;
static constexpr float TWO_PI = 6.28318530718f;

// Stałe na GPU — parametry boida per-gatunek
__constant__ BoidParams d_params[MAX_SPECIES];

// Zapisuje geometrię pojedynczej ryby (wydłużony trójkąt-strzałka) do VBO
__device__ inline void write_boid_triangle(float* vbo, int idx, float px, float py, float vx, float vy, int species)
{
    float len = sqrtf(vx * vx + vy * vy);
    float fx = 1.0f;
    float fy = 0.0f;
    if (len > 1e-6f) {
        fx = vx / len;
        fy = vy / len;
    }

    // Wektor prostopadły do kierunku ruchu
    float rx = -fy;
    float ry = fx;

    constexpr float L = 6.0f;   // długość od środka do czubka
    constexpr float B = 3.6f;   // długość do podstawy (tyłu)
    constexpr float W = 2.4f;   // połowa szerokości podstawy

    float s = static_cast<float>(species);
    int base = idx * 9;

    // Wierzchołek 0: czubek (nos strzałki)
    vbo[base + 0] = px + fx * L;
    vbo[base + 1] = py + fy * L;
    vbo[base + 2] = s;

    // Wierzchołek 1: lewy tył
    vbo[base + 3] = px - fx * B + rx * W;
    vbo[base + 4] = py - fy * B + ry * W;
    vbo[base + 5] = s;

    // Wierzchołek 2: prawy tył
    vbo[base + 6] = px - fx * B - rx * W;
    vbo[base + 7] = py - fy * B - ry * W;
    vbo[base + 8] = s;
}

__global__ void boids_init_kernel(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species,
                                  int N, int num_species, unsigned long long seed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    curandStatePhilox4_32_10_t state;
    curand_init(seed, static_cast<unsigned long long>(i), 0, &state);

    constexpr float margin = 40.0f;
    float px = margin + curand_uniform(&state) * (static_cast<float>(WINDOW_W) - 2.0f * margin);
    float py = margin + curand_uniform(&state) * (static_cast<float>(WINDOW_H) - 2.0f * margin);

    float angle = curand_uniform(&state) * TWO_PI;
    float speed = 60.0f + curand_uniform(&state) * 100.0f;

    d_pos_x[i] = px;
    d_pos_y[i] = py;
    d_vel_x[i] = cosf(angle) * speed;
    d_vel_y[i] = sinf(angle) * speed;
    d_species[i] = i % num_species;
}

// Tymczasowy kernel testowy (Etap 3): prosty ruch + odbicie od krawędzi + zapis trójkątów do VBO
__global__ void boids_step_test_kernel(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y,
                                       const int* d_species, int N, float dt, float* d_vbo_ptr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) {
        return;
    }

    float px = d_pos_x[i];
    float py = d_pos_y[i];
    float vx = d_vel_x[i];
    float vy = d_vel_y[i];
    int sp = d_species[i];

    // Skaluj prędkość do max_speed gatunku (reaguje już na klawisze T/G)
    float max_speed = d_params[sp].max_speed;
    float speed = sqrtf(vx * vx + vy * vy);
    if (speed > max_speed && speed > 1e-6f) {
        float scale = max_speed / speed;
        vx *= scale;
        vy *= scale;
    }

    px += vx * dt;
    py += vy * dt;

    constexpr float pad = 10.0f;
    if (px < pad) {
        px = pad;
        vx = fabsf(vx);
    } else if (px > static_cast<float>(WINDOW_W) - pad) {
        px = static_cast<float>(WINDOW_W) - pad;
        vx = -fabsf(vx);
    }

    if (py < pad) {
        py = pad;
        vy = fabsf(vy);
    } else if (py > static_cast<float>(WINDOW_H) - pad) {
        py = static_cast<float>(WINDOW_H) - pad;
        vy = -fabsf(vy);
    }

    d_pos_x[i] = px;
    d_pos_y[i] = py;
    d_vel_x[i] = vx;
    d_vel_y[i] = vy;

    write_boid_triangle(d_vbo_ptr, i, px, py, vx, vy, sp);
}

void boids_init(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species, int N, int num_species)
{
    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    unsigned long long seed = static_cast<unsigned long long>(time(nullptr));

    boids_init_kernel<<<blocks, BLOCK_SIZE>>>(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, N, num_species, seed);
    gpuErrchk(cudaPeekAtLastError());
}

void boids_step(float* d_pos_x, float* d_pos_y, float* d_vel_x, float* d_vel_y, int* d_species, int N, int num_species,
                const BoidParams* params, float dt, float* d_vbo_ptr)
{
    (void)num_species;

    gpuErrchk(cudaMemcpyToSymbol(d_params, params, MAX_SPECIES * sizeof(BoidParams)));

    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    boids_step_test_kernel<<<blocks, BLOCK_SIZE>>>(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, N, dt, d_vbo_ptr);
    gpuErrchk(cudaPeekAtLastError());
}
