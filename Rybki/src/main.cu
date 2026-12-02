#include "params.h"
#include "boids.cuh"
#include "render.cuh"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

// ---- Stan globalny ----
static int g_N = 10000;
static int g_num_species = 1;
static bool g_paused = false;
static int g_edit_species = 0;
static BoidParams g_params[MAX_SPECIES];

// Bufory GPU
static float* d_pos_x = nullptr;
static float* d_pos_y = nullptr;
static float* d_vel_x = nullptr;
static float* d_vel_y = nullptr;
static int* d_species = nullptr;

// ---- Keyboard ----
static void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods)
{
    // TODO: obsługa klawiszy zmiany parametrów (sep/ali/coh/radius), pauzy, wyjścia
}

int main(int argc, char* argv[])
{
    if (argc >= 2) g_N = atoi(argv[1]);
    if (argc >= 3) g_num_species = atoi(argv[2]);

    // ---- GLFW + OpenGL ----
    // TODO: inicjalizacja okna

    // ---- GLAD ----
    // TODO: gladLoadGL

    // ---- Alokacja GPU ----
    cudaMalloc(&d_pos_x, g_N * sizeof(float));
    cudaMalloc(&d_pos_y, g_N * sizeof(float));
    cudaMalloc(&d_vel_x, g_N * sizeof(float));
    cudaMalloc(&d_vel_y, g_N * sizeof(float));
    cudaMalloc(&d_species, g_N * sizeof(int));

    // ---- Init symulacji i renderowania ----
    boids_init(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, g_N, g_num_species);
    RenderState rs;
    render_init(rs, g_N);

    // ---- Pętla główna ----
    while (/* !glfwWindowShouldClose */ true) {
        float dt = 0.016f; // TODO: liczyć z zegara

        if (!g_paused) {
            float* vbo_ptr = render_map_vbo(rs);
            boids_step(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species,
                       g_N, g_num_species, g_params,
                       dt, vbo_ptr);
            render_unmap_vbo(rs);
        }

        render_draw(rs, WINDOW_W, WINDOW_H);
        // TODO: glfwSwapBuffers, glfwPollEvents
        break; // usunąć po init GLFW
    }

    // ---- Sprzątanie ----
    render_cleanup(rs);
    cudaFree(d_pos_x); 
    cudaFree(d_pos_y);
    cudaFree(d_vel_x);
    cudaFree(d_vel_y);
    cudaFree(d_species);
    return 0;
}
