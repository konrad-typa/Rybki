#pragma once
#include <glad/gl.h>
#include "params.h"

struct RenderState {
    GLuint vao;
    GLuint vbo;
    GLuint shader_program;
};

// Tworzy VAO/VBO, kompiluje shadery, rejestruje VBO w CUDA
bool render_init(RenderState& rs, int N);

// Mapuje VBO do CUDA — zwraca wskaźnik do zapisu przez kernel
float* render_map_vbo(RenderState& rs);
void render_unmap_vbo(RenderState& rs);

// Rysuje wszystkie ryby
void render_draw(const RenderState& rs, int window_w, int window_h);

void render_cleanup(RenderState& rs);
