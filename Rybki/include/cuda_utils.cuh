#pragma once

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdexcept>

inline void gpuAssert(cudaError_t code, const char* file, int line)
{
    if (code != cudaSuccess) {
        char msg[512];
        snprintf(msg, sizeof(msg), "CUDA error: %s (%s:%d)", cudaGetErrorString(code), file, line);
        throw std::runtime_error(msg);
    }
}

inline void gpuWarnImpl(cudaError_t code, const char* file, int line)
{
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA cleanup warning: %s (%s:%d)\n", cudaGetErrorString(code), file, line);
    }
}

#define gpuErrchk(ans)                        \
    do {                                      \
        gpuAssert((ans), __FILE__, __LINE__); \
    } while (0)

#define gpuWarn(ans)                            \
    do {                                        \
        gpuWarnImpl((ans), __FILE__, __LINE__); \
    } while (0)
