# Rybki — GPU-Accelerated 2D Boids Simulation

**Author:** Konrad Typa

Real-time 2D flocking simulation (Reynolds' Boids model) accelerated with **CUDA** and rendered via **OpenGL 3.3**, capable of simulating **100,000 boids at ~196 FPS** (and **300,000+ boids at 30+ FPS**) on a single GPU using a uniform spatial grid and zero-copy CUDA–OpenGL interoperability.

![Rybki simulation — 100,000 boids at 195.7 FPS](benchmark/siatka-win-100k.png)

## Key Features

- **GPU-Accelerated Physics (CUDA + Thrust):** Uniform 3×3 spatial hash grid with GPU radix sort (`thrust::sort_by_key`) and Structure-of-Arrays (SoA) memory layout, reducing neighbor search from $O(N^2)$ to local 9-cell lookups (~8× speedup over naive).
- **Zero-Copy CUDA–OpenGL Interop:** Writes triangle vertices directly into OpenGL VBOs on the GPU, with an automatic host-RAM fallback for environments without interop support (e.g., WSL).
- **Multi-Species Simulation:** Up to 4 independent fish species, each rendered in a distinct color with customizable flocking behavior (perception radius, separation, alignment, cohesion, max speed, and max steering force).
- **Real-Time Controls:** Interactive parameter tuning, species switching, pause/resume, and live FPS monitoring in the window title bar.
- **2D World (`1280 × 720`):** Arrow-shaped triangle boids with smooth boundary steering at screen edges.

---

## Getting Started

### Prerequisites

- NVIDIA GPU with **CUDA** and **OpenGL 3.3** support
- **CUDA Toolkit** (`Thrust`, `cuRAND`)
- **CMake ≥ 3.18** and a **C++17** compiler
- `GLFW` and `GLAD` are bundled in `Rybki/dependencies/`

### Build

Run all build commands from the `Rybki/` directory:

```bash
# Linux / WSL
make                 # Release build (use `make clean` to remove build/)

# Windows (CMake + Visual Studio)
cmake -B build
cmake --build build --config Release
```

### Usage

```text
rybki [N] [species]
```

- `N` — number of boids (`N >= 1`, default: `100000`)
- `species` — number of species (`1..4`, default: `4`)

On startup, the console prints the keyboard controls and the detected VBO transfer mode: **interop (zero-copy)** or **fallback** (when CUDA–OpenGL interop is unavailable, e.g., under WSL).

---

## Controls & Default Species

### Keyboard Controls

| Key | Action | Step | Range |
| :--- | :--- | :---: | :---: |
| `SPACE` | Pause / Resume | — | — |
| `1`..`4` | Select active species | — | `1 .. species` |
| `Q` / `A` | Perception radius (`R`) + / − | ±5 px | `16 .. 150` |
| `W` / `S` | Separation (`Sep`) + / − | ±0.1 | `0 .. 10` |
| `E` / `D` | Alignment (`Ali`) + / − | ±0.1 | `0 .. 10` |
| `R` / `F` | Cohesion (`Coh`) + / − | ±0.1 | `0 .. 10` |
| `T` / `G` | Max speed (`Spd`) + / − | ±15 | `20 .. 600` |
| `Y` / `H` | Max steering force (`Frc`) + / − | ±15 | `10 .. 500` |
| `0` / `Backspace` | Reset parameters | — | — |
| `ESC` | Quit | — | — |

### Window Title Bar & Species Presets

The title bar refreshes every 0.25 s, displaying boid count, FPS, active species, and its parameters:

```text
Rybki | N=100000 | 195.7 FPS | [G1/4] R=40 Sep=1.6 Ali=1.2 Coh=1.1 Spd=200 Frc=180
```

| Species | Color | Behavior Profile | `R` | `Sep` | `Ali` | `Coh` | `Spd` | `Frc` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1** | Cyan | Compact, fast-moving schools | 40 | 1.6 | 1.2 | 1.1 | 200 | 180 |
| **G2** | Orange | Wide perception, sweeping waves | 70 | 1.3 | 1.4 | 0.9 | 140 | 110 |
| **G3** | Green | Strong separation, loose swarms | 50 | 2.8 | 0.8 | 0.4 | 170 | 160 |
| **G4** | Magenta | Agile, sharp turns | 35 | 1.5 | 1.5 | 1.4 | 240 | 260 |

---

## Project Architecture

```text
Rybki/
├── CMakeLists.txt
├── Makefile
├── dependencies/
│   ├── glad/                   # OpenGL 3.3 Core loader
│   └── glfw/                   # Windowing, OpenGL context, keyboard input
├── include/
│   ├── params.h                # Window constants, BoidParams struct
│   ├── boids.cuh               # Simulation interface
│   ├── render.cuh              # Renderer interface
│   └── cuda_utils.cuh          # CUDA error-handling macros
└── src/
    ├── main.cu                 # Entry point, main loop, FPS counter
    ├── boids.cu                # GPU simulation kernels (spatial grid + Boids)
    └── render.cu               # Shaders, VAO/VBO, CUDA–OpenGL interop / fallback
```

- **3×3 Spatial Grid (`boids.cu`):** Every frame, boids are hashed into uniform grid cells, sorted on the GPU (`thrust::sort_by_key`), and reordered into SoA buffers so the physics kernel only inspects the 9 neighboring cells instead of all $N$ agents.
- **VBO Rendering (`render.cu`):** By default, CUDA writes triangle geometry directly into an OpenGL VBO (*interop / zero-copy*). If interop is unsupported (e.g., WSL), it automatically switches to a *fallback* path copying VBO data through host RAM.

---

## Performance Benchmarks

**Test Environment:** NVIDIA GeForce RTX 5060 (8 GB VRAM), `1280 × 720` window, 4 species (default presets).  
**Configurations:** Naive $O(N^2)$ vs. **3×3 Spatial Grid**; **Win** = CUDA–OpenGL interop (*zero-copy*), **WSL** = *fallback* mode (GPU → CPU → OpenGL VBO copy).

| $N$ | Naive Win [FPS] | Naive WSL [FPS] | Grid Win [FPS] | Grid WSL [FPS] | Grid vs. Naive (Win) | Interop vs. Fallback (Grid) |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 50k | 75.0 | 60.5 | — | — | — | — |
| 60k | 55.0 | 48.6 | — | — | — | — |
| 70k | 41.0 | 38.2 | — | — | — | — |
| 80k | 33.9 | 29.0 | — | — | — | — |
| 85k | 31.0 | 27.9 | **248.3** | 110.5 | 8.0× (+701%) | +125% |
| 90k | 28.1 | 24.6 | **240.6** | 119.9 | 8.6× (+756%) | +101% |
| 100k | 23.8 | 20.8 | **195.7** | 108.7 | 8.2× (+722%) | +80% |
| 200k | 6.7 | 6.4 | **62.5** | 46.6 | 9.3× (+833%) | +34% |
| 250k | — | — | **38.9** | 32.4 | — | +20% |
| 300k | — | — | **31.6** | 26.7 | — | +18% |
| 500k | — | — | **14.7** | 13.9 | — | +6% |

### Key Takeaways

- **Spatial Grid Speedup:** The 3×3 spatial grid accelerates the simulation by **~8.5× on average** (+701% to +833%) on Windows, raising the 30 FPS threshold from ~85k to **300k boids** on Windows (and 250k on WSL).
- **Zero-Copy Interop:** Eliminating host-RAM VBO copies saves ~4–6 ms per frame, delivering **+80% to +125% higher FPS** at 85k–100k boids. At 500k boids, physics computation dominates frame time again, narrowing the gap to +6%.
- **Density Bottleneck:** At 300k–500k boids, temporary ~50% FPS drops can occur when large flocks converge into very dense clusters occupying only a few grid cells.
