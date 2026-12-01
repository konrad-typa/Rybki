#include "boids.cuh"
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <device_launch_parameters.h>

// ============================================================
//  Stałe na GPU — parametry boida per-gatunek
// ============================================================
__constant__ BoidParams d_params[MAX_SPECIES];
