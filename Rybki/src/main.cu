#include "boids.cuh"
#include "cuda_utils.cuh"
#include "params.h"
#include "render.cuh"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <stdexcept>
#include <stdio.h>

#ifdef _WIN32
// wymuszenie OpenGL na dedykowanej karcie NVIDIA (bo mam też zintegrowaną)
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

// stan globalny
static int g_N = 100000;
static int g_num_species = MAX_SPECIES;
static bool g_paused = false;
static int g_edit_species = 0;
static BoidParams g_params[MAX_SPECIES];

// bufory GPU
static float* d_pos_x = nullptr;
static float* d_pos_y = nullptr;
static float* d_vel_x = nullptr;
static float* d_vel_y = nullptr;
static int* d_species = nullptr;

static float clamp(float v, float lo, float hi)
{
    if (v < lo)
        return lo;
    if (v > hi)
        return hi;
    return v;
}

static void init_default_params()
{
    // gatunek 0: zwarte, szybkie ławice
    g_params[0] = {40, 1.6f, 1.2f, 1.1f, 200, 180};
    // gatunek 1: duży zasięg, spokojne szerokie fale
    g_params[1] = {70, 1.3f, 1.4f, 0.9f, 140, 110};
    // gatunek 2: silna separacja, luźne grupy
    g_params[2] = {50, 2.8f, 0.8f, 0.4f, 170, 160};
    // gatunek 3: bardzo zwinne, szybkie skręty
    g_params[3] = {35, 1.5f, 1.5f, 1.4f, 240, 260};
}

static void print_controls()
{
    printf("=== Sterowanie ===\n");
    printf("  SPACE        : Pauza / Wznowienie\n");
    printf("  1..%d         : Wybór edytowanego gatunku\n", g_num_species);
    printf("  Q / A        : Promień widzenia (R) + / -\n");
    printf("  W / S        : Separacja (Sep) + / -\n");
    printf("  E / D        : Wyrównanie (Ali) + / -\n");
    printf("  R / F        : Spójność (Coh) + / -\n");
    printf("  T / G        : Maks. prędkość (Spd) + / -\n");
    printf("  Y / H        : Maks. siła skrętu (Frc) + / -\n");
    printf("  0 / BCKSPC   : Reset parametrów\n");
    printf("  ESC          : Wyjście\n");
    printf("===================\n");
}

// obsługa klawiatury
static void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods)
{
    // pozbycie się ostrzeżeń (te zmienne trzeba przekazać)
    (void)scancode;
    (void)mods;

    if (action == GLFW_RELEASE) {
        return;
    }

    // akcje jednorazowe
    if (action == GLFW_PRESS) {
        if (key == GLFW_KEY_ESCAPE) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
            return;
        }
        if (key == GLFW_KEY_SPACE) {
            g_paused = !g_paused;
            return;
        }
        if ((key >= GLFW_KEY_1 && key <= GLFW_KEY_4) || (key >= GLFW_KEY_KP_1 && key <= GLFW_KEY_KP_4)) {
            int chosen = (key >= GLFW_KEY_KP_1) ? (key - GLFW_KEY_KP_1) : (key - GLFW_KEY_1);
            if (chosen < g_num_species) {
                g_edit_species = chosen;
            }
            return;
        }
        if (key == GLFW_KEY_0 || key == GLFW_KEY_KP_0 || key == GLFW_KEY_BACKSPACE) {
            init_default_params();
            return;
        }
    }

    // zmiany parametrów dla gatunku (kolejność zgodna z paskiem tytułu: R, Sep, Ali, Coh, Spd, Frc)
    BoidParams& p = g_params[g_edit_species];
    switch (key) {
        case GLFW_KEY_Q:
            p.perception_radius = clamp(p.perception_radius + 5, 16, 150);
            break;
        case GLFW_KEY_A:
            p.perception_radius = clamp(p.perception_radius - 5, 16, 150);
            break;
        case GLFW_KEY_W:
            p.sep_weight = clamp(p.sep_weight + 0.1f, 0, 10);
            break;
        case GLFW_KEY_S:
            p.sep_weight = clamp(p.sep_weight - 0.1f, 0, 10);
            break;
        case GLFW_KEY_E:
            p.ali_weight = clamp(p.ali_weight + 0.1f, 0, 10);
            break;
        case GLFW_KEY_D:
            p.ali_weight = clamp(p.ali_weight - 0.1f, 0, 10);
            break;
        case GLFW_KEY_R:
            p.coh_weight = clamp(p.coh_weight + 0.1f, 0, 10);
            break;
        case GLFW_KEY_F:
            p.coh_weight = clamp(p.coh_weight - 0.1f, 0, 10);
            break;
        case GLFW_KEY_T:
            p.max_speed = clamp(p.max_speed + 15, 20, 600);
            break;
        case GLFW_KEY_G:
            p.max_speed = clamp(p.max_speed - 15, 20, 600);
            break;
        case GLFW_KEY_Y:
            p.max_force = clamp(p.max_force + 15, 10, 500);
            break;
        case GLFW_KEY_H:
            p.max_force = clamp(p.max_force - 15, 10, 500);
            break;
        default:
            break;
    }
}

// inicjalizacja okna (GLFW + GLAD)
static GLFWwindow* init_window(int width, int height, const char* title, bool& glfw_initialized)
{
    if (!glfwInit()) {
        throw std::runtime_error("GLFW initialization failed");
    }
    glfw_initialized = true;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);

    GLFWwindow* window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!window) {
        throw std::runtime_error("failed to create GLFW window");
    }

    glfwMakeContextCurrent(window);
    glfwSetKeyCallback(window, key_callback);
    glfwSwapInterval(0);  // wyłączenie VSync

    if (!gladLoadGL((GLADloadfunc)glfwGetProcAddress)) {
        glfwDestroyWindow(window);
        throw std::runtime_error("failed to load GLAD");
    }

    return window;
}

int main(int argc, char* argv[])
{
    if (argc > 3) {
        fprintf(stderr, "Usage: rybki [N >= 1] [species 1..%d]\n", MAX_SPECIES);
        return EXIT_FAILURE;
    }
    if (argc >= 2) {
        g_N = std::atoi(argv[1]);
    }
    if (argc == 3) {
        g_num_species = std::atoi(argv[2]);
    }
    if (g_N < 1 || g_num_species < 1 || g_num_species > MAX_SPECIES) {
        fprintf(stderr, "Invalid arguments.\nUsage: rybki [N >= 1] [species 1..%d]\n", MAX_SPECIES);
        return EXIT_FAILURE;
    }

    init_default_params();
    print_controls();

    GLFWwindow* window = nullptr;
    bool glfw_initialized = false;
    RenderState rs{};
    int exit_code = 0;

    try {
        window = init_window(WINDOW_W, WINDOW_H, "Rybki - Boids CUDA", glfw_initialized);

        // alokacja pamięci na GPU
        gpuErrchk(cudaMalloc(&d_pos_x, g_N * sizeof(float)));
        gpuErrchk(cudaMalloc(&d_pos_y, g_N * sizeof(float)));
        gpuErrchk(cudaMalloc(&d_vel_x, g_N * sizeof(float)));
        gpuErrchk(cudaMalloc(&d_vel_y, g_N * sizeof(float)));
        gpuErrchk(cudaMalloc(&d_species, g_N * sizeof(int)));

        // inicjalizacja symulacji i renderowania
        boids_init(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, g_N, g_num_species);
        if (!render_init(rs, g_N)) {
            throw std::runtime_error("Failed to initialize renderer");
        }

        // do liczenia fps
        double prev_time = glfwGetTime();
        double fps_timer = prev_time;
        int fps_count = 0;

        // pętla główna
        while (!glfwWindowShouldClose(window)) {
            double now = glfwGetTime();
            float dt = (float)(now - prev_time);
            prev_time = now;
            if (dt > 0.05f) {
                dt = 0.05f;
            }

            // obliczenia na GPU
            if (!g_paused) {
                float* vbo_ptr = render_map_vbo(rs);
                boids_step(d_pos_x, d_pos_y, d_vel_x, d_vel_y, d_species, g_N, g_num_species, g_params, dt, vbo_ptr);
                render_unmap_vbo(rs);
            }

            // rysowanie, zbieranie danych do obsługi okna
            render_draw(rs, WINDOW_W, WINDOW_H);
            glfwSwapBuffers(window);
            glfwPollEvents();

            fps_count++;
            double fps_elapsed = now - fps_timer;
            if (fps_elapsed >= 0.25) {
                double fps = fps_count / fps_elapsed;
                const BoidParams& p = g_params[g_edit_species];
                char title[256];
                snprintf(title, sizeof(title),
                         "Rybki | N=%d | %.1f FPS%s | [G%d/%d] R=%.0f Sep=%.1f Ali=%.1f Coh=%.1f Spd=%.0f Frc=%.0f",
                         g_N, fps, g_paused ? " [PAUZA]" : "", g_edit_species + 1, g_num_species, p.perception_radius,
                         p.sep_weight, p.ali_weight, p.coh_weight, p.max_speed, p.max_force);
                glfwSetWindowTitle(window, title);
                fps_count = 0;
                fps_timer = now;
            }
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        exit_code = 1;
    }

    // sprzątanie
    render_cleanup(rs);
    boids_cleanup();
    gpuWarn(cudaFree(d_pos_x));
    gpuWarn(cudaFree(d_pos_y));
    gpuWarn(cudaFree(d_vel_x));
    gpuWarn(cudaFree(d_vel_y));
    gpuWarn(cudaFree(d_species));
    if (window) {
        glfwDestroyWindow(window);
    }
    if (glfw_initialized) {
        glfwTerminate();
    }

    return exit_code;
}
