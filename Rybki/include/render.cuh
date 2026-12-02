#pragma once
#include <glad/gl.h>
#include <stddef.h>

struct cudaGraphicsResource;

struct RenderState {
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint shader_program = 0;
    cudaGraphicsResource* cuda_vbo_res = nullptr;
    bool vbo_mapped = false;
    bool use_interop = false;
    float* d_vbo_fallback = nullptr;
    float* h_vbo_fallback = nullptr;
    size_t vbo_bytes = 0;
    int num_boids = 0;
};

// tworzy VAO/VBO, kompiluje shadery, rejestruje VBO w CUDA
bool render_init(RenderState& rs, int N);

// mapuje VBO do CUDA — zwraca wskaźnik do zapisu przez kernel
float* render_map_vbo(RenderState& rs);
void render_unmap_vbo(RenderState& rs);

// rysuje wszystkie ryby
void render_draw(const RenderState& rs, int window_w, int window_h);

void render_cleanup(RenderState& rs);
