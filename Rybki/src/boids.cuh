#pragma once
#include "params.h"

// Inicjalizacja ryb na GPU (losowe pos/vel, przypisanie gatunków)
void boids_init(float* d_pos_x, float* d_pos_y,
                float* d_vel_x, float* d_vel_y,
                int*   d_species,
                int N, int num_species);

// Jeden krok symulacji — aktualizuje pos/vel, zapisuje geometrię do VBO
void boids_step(float* d_pos_x, float* d_pos_y,
                float* d_vel_x, float* d_vel_y,
                int*   d_species,
                int N, int num_species,
                const BoidParams* params,
                float dt, float* d_vbo_ptr);
