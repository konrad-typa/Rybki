#include "render.cuh"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <cuda_gl_interop.h>
#include <stdio.h>
#include <string.h>

// ============================================================
//  Shadery GLSL (wbudowane jako stringi)
// ============================================================

static const char* VERT_SRC = R"glsl(
#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in float a_species;

uniform vec2 u_world_size;   // (width, height)
uniform vec3 u_colors[4];    // kolory gatunków

out vec3 v_color;

void main() {
    // NDC: [0,world] -> [-1,1]
    vec2 ndc = (a_pos / u_world_size) * 2.0 - 1.0;
    ndc.y = -ndc.y;  // Y w górę
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_color = u_colors[int(a_species)];
}
)glsl";

static const char* FRAG_SRC = R"glsl(
#version 330 core
in  vec3 v_color;
out vec4 frag_color;
void main() {
    frag_color = vec4(v_color, 1.0);
}
)glsl";

bool render_init(RenderState& rs, int N) {
    return 1;
}

// Mapuje VBO do CUDA — zwraca wskaźnik do zapisu przez kernel

float* render_map_vbo(RenderState& rs) {
    return nullptr;
}
void render_unmap_vbo(RenderState& rs) {
    return;
}

// Rysuje wszystkie ryby
void render_draw(const RenderState& rs, int window_w, int window_h) {
    return;
}

void render_cleanup(RenderState& rs) {
    return;
}