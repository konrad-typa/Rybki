#include "boids.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>

// ============================================================
//  Stałe na GPU — parametry boida per-gatunek
// ============================================================
__constant__ BoidParams d_params[MAX_SPECIES];

void boids_init(float* d_pos_x, float* d_pos_y,
                float* d_vel_x, float* d_vel_y,
                int*   d_species,
                int N, int num_species)
{
    return;
}

void boids_step(float* d_pos_x, float* d_pos_y,
                float* d_vel_x, float* d_vel_y,
                int*   d_species,
                int N, int num_species,
                const BoidParams* params,
                float dt, float* d_vbo_ptr)
{
    return;
}