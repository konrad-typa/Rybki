#include "render.cuh"
#include "cuda_utils.cuh"
#include "params.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <cuda_gl_interop.h>
#include <stdio.h>

// shadery GLSL (wbudowane jako stringi)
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

static GLuint compile_shader(GLenum type, const char* src)
{
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);

    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        fprintf(stderr, "Shader compile error (%s): %s\n", type == GL_VERTEX_SHADER ? "VERT" : "FRAG", log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

// inicjalizacja pamięci VAO, VBO, ustawienia grafiki
bool render_init(RenderState& rs, int N)
{
    rs.num_boids = N;

    // kompilacja i linkowanie shaderów (vert i frag są tymczasowe)
    GLuint vert = compile_shader(GL_VERTEX_SHADER, VERT_SRC);
    if (!vert) {
        return false;
    }
    GLuint frag = compile_shader(GL_FRAGMENT_SHADER, FRAG_SRC);
    if (!frag) {
        glDeleteShader(vert);
        return false;
    }

    rs.shader_program = glCreateProgram();
    glAttachShader(rs.shader_program, vert);
    glAttachShader(rs.shader_program, frag);
    glLinkProgram(rs.shader_program);

    glDeleteShader(vert);
    glDeleteShader(frag);

    // sprawdzenie błędów linkowania shaderów
    GLint linked = 0;
    glGetProgramiv(rs.shader_program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[512];
        glGetProgramInfoLog(rs.shader_program, sizeof(log), nullptr, log);
        fprintf(stderr, "Shader link error: %s\n", log);
        glDeleteProgram(rs.shader_program);
        rs.shader_program = 0;
        return false;
    }

    // ustawienie stałych rysowania (rozmiar świata i kolory 4 gatunków)
    glUseProgram(rs.shader_program);
    GLint loc_world = glGetUniformLocation(rs.shader_program, "u_world_size");
    glUniform2f(loc_world, (float)WINDOW_W, (float)WINDOW_H);

    static const float colors[MAX_SPECIES * 3] = {
        0.25f, 0.85f, 1,      // Gatunek 0: cyjan
        1,     0.5f,  0.25f,  // Gatunek 1: pomarańcz
        0.45f, 0.95f, 0.45f,  // Gatunek 2: zieleń
        0.9f,  0.4f,  1,      // Gatunek 3: magenta
    };
    GLint loc_colors = glGetUniformLocation(rs.shader_program, "u_colors");
    glUniform3fv(loc_colors, MAX_SPECIES, colors);
    glUseProgram(0);

    // tworzenie VAO i VBO: 3 wierzchołki/ryba * 3 floaty/wierzchołek = 9 floatów/ryba
    const size_t vbo_bytes = (size_t)N * 9 * sizeof(float);

    glGenVertexArrays(1, &rs.vao);
    glBindVertexArray(rs.vao);

    glGenBuffers(1, &rs.vbo);
    glBindBuffer(GL_ARRAY_BUFFER, rs.vbo);

    // alokacja bufora w VRAM
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)vbo_bytes, nullptr, GL_DYNAMIC_DRAW);

    // location 0: pozycja wierzchołka (vec2)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)(0));
    glEnableVertexAttribArray(0);

    // location 1: gatunek ryby (float)
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    // zwolnienie obiektów
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    // rejestracja VBO w CUDA (fallback gdy nie mozna pisać bezpośrednio do tego obszaru pamięci)
    const char* gl_renderer = (const char*)(glGetString(GL_RENDERER));
    printf("OpenGL Renderer: %s\n", gl_renderer ? gl_renderer : "unknown");

    rs.vbo_bytes = vbo_bytes;
    cudaError_t interop_err =
        cudaGraphicsGLRegisterBuffer(&rs.cuda_vbo_res, rs.vbo, cudaGraphicsRegisterFlagsWriteDiscard);

    if (interop_err == cudaSuccess) {
        rs.use_interop = true;
        printf("Tryb VBO: CUDA-OpenGL interop (zero-copy)\n");
    } else if (interop_err == cudaErrorOperatingSystem || interop_err == cudaErrorNotSupported) {
        cudaGetLastError();  // czyszczenie błędu
        rs.cuda_vbo_res = nullptr;
        rs.use_interop = false;
        fprintf(stderr, "Uwaga: CUDA-OpenGL interop niedostępny (%s) — komunikacja przez fallback\n",
                cudaGetErrorString(interop_err));
        gpuErrchk(cudaMalloc(&rs.d_vbo_fallback, vbo_bytes));
        gpuErrchk(cudaMallocHost(&rs.h_vbo_fallback, vbo_bytes));
    } else {
        gpuErrchk(interop_err);
    }

    float* d_vbo = render_map_vbo(rs);
    gpuErrchk(cudaMemset(d_vbo, 0, vbo_bytes));
    render_unmap_vbo(rs);

    return true;
}

// mapuje VBO do CUDA — zwraca pointer do zapisu przez kernel
float* render_map_vbo(RenderState& rs)
{
    if (rs.use_interop) {
        gpuErrchk(cudaGraphicsMapResources(1, &rs.cuda_vbo_res, 0));
        rs.vbo_mapped = true;

        float* d_ptr = nullptr;
        size_t num_bytes = 0;
        gpuErrchk(cudaGraphicsResourceGetMappedPointer((void**)(&d_ptr), &num_bytes, rs.cuda_vbo_res));
        return d_ptr;
    }
    return rs.d_vbo_fallback;
}

// zwalnia pointer do rysowania przez OpenGL
void render_unmap_vbo(RenderState& rs)
{
    if (rs.use_interop) {  // odblokowanie bufora dla OpenGL
        if (!rs.vbo_mapped || !rs.cuda_vbo_res) {
            return;
        }
        gpuErrchk(cudaGraphicsUnmapResources(1, &rs.cuda_vbo_res, 0));
        rs.vbo_mapped = false;
    } else if (rs.d_vbo_fallback && rs.h_vbo_fallback) {  // kopiowanie GPU -> CPU -> bufor OpenGl
        gpuErrchk(cudaMemcpy(rs.h_vbo_fallback, rs.d_vbo_fallback, rs.vbo_bytes, cudaMemcpyDeviceToHost));
        glBindBuffer(GL_ARRAY_BUFFER, rs.vbo);
        glBufferSubData(GL_ARRAY_BUFFER, 0, (GLsizeiptr)rs.vbo_bytes, rs.h_vbo_fallback);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }
}

// rysowanie wszystkich ryb
void render_draw(const RenderState& rs, int window_w, int window_h)
{
    glViewport(0, 0, window_w, window_h);
    glClearColor(0.04f, 0.07f, 0.13f, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(rs.shader_program);
    glBindVertexArray(rs.vao);
    glDrawArrays(GL_TRIANGLES, 0, 3 * rs.num_boids);
    glBindVertexArray(0);
    glUseProgram(0);
}

// sprzątanie
void render_cleanup(RenderState& rs)
{
    if (rs.cuda_vbo_res) {
        if (rs.vbo_mapped) {
            gpuWarn(cudaGraphicsUnmapResources(1, &rs.cuda_vbo_res, 0));
            rs.vbo_mapped = false;
        }
        gpuWarn(cudaGraphicsUnregisterResource(rs.cuda_vbo_res));
        rs.cuda_vbo_res = nullptr;
    }
    if (rs.d_vbo_fallback) {
        gpuWarn(cudaFree(rs.d_vbo_fallback));
        rs.d_vbo_fallback = nullptr;
    }
    if (rs.h_vbo_fallback) {
        gpuWarn(cudaFreeHost(rs.h_vbo_fallback));
        rs.h_vbo_fallback = nullptr;
    }
    if (rs.vbo) {
        glDeleteBuffers(1, &rs.vbo);
        rs.vbo = 0;
    }
    if (rs.vao) {
        glDeleteVertexArrays(1, &rs.vao);
        rs.vao = 0;
    }
    if (rs.shader_program) {
        glDeleteProgram(rs.shader_program);
        rs.shader_program = 0;
    }
    rs.use_interop = false;
    rs.vbo_bytes = 0;
    rs.num_boids = 0;
}
