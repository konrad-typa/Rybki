#pragma once

// Wymiary okna
static constexpr int WINDOW_W = 1280;
static constexpr int WINDOW_H = 720;

static constexpr int MAX_SPECIES = 4;

// Parametry boida — jeden zestaw per gatunek
struct BoidParams {
    float perception_radius;
    float sep_weight;
    float ali_weight;
    float coh_weight;
    float max_speed;
    float max_force;
};
