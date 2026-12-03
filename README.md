# Zadanie 1.4 – Rybki

Konrad Typa

## 1. Cel i założenia

Wizualizacja w czasie rzeczywistym dwuwymiarowej symulacji ławicy ryb (model Boids).

- Przestrzeń 2D `1280 × 720` z zawracaniem przy krawędziach.
- Ryba reprezentowana jako strzałka (trójkąt).
- Stała liczba ryb $N$ ustalana przy starcie.
- Obsługa do 4 gatunków ryb o niezależnych parametrach.
- Modyfikacja parametrów i pauza w czasie rzeczywistym.

---

## 2. Instrukcja użytkownika

### 2.1 Wymagania i kompilacja

**Wymagania:** karta NVIDIA (CUDA + OpenGL 3.3), CUDA Toolkit (`Thrust`, `cuRAND`), CMake ≥ 3.18, kompilator C++17. Biblioteki GLFW i GLAD znajdują się w `Rybki/dependencies/`.

Wszystkie polecenia wykonuje się w katalogu `Rybki/`:

```bash
# Linux / WSL
make                 # budowanie (Release); make clean usuwa build/

# Windows (CMake + Visual Studio)
cmake -B build
cmake --build build --config Release
```

### 2.2 Uruchamianie

```text
rybki [N] [species]
```
- `N` — liczba ryb (`N >= 1`, domyślnie `100000`),
- `species` — liczba gatunków (`1..4`, domyślnie `4`).

Po starcie konsola wypisuje listę sterowania oraz wykryty tryb VBO: **interop (zero-copy)** albo **fallback** (gdy środowisko nie wspiera CUDA–OpenGL interop, np. WSL).

### 2.3 Sterowanie

| Klawisz | Działanie | Krok | Zakres |
| :--- | :--- | :---: | :---: |
| `SPACE` | Pauza / wznowienie | — | — |
| `1`..`4` | Wybór edytowanego gatunku | — | `1 .. species` |
| `Q` / `A` | Promień widzenia (`R`) + / − | ±5 px | `16 .. 150` |
| `W` / `S` | Separacja (`Sep`) + / − | ±0,1 | `0 .. 10` |
| `E` / `D` | Wyrównanie (`Ali`) + / − | ±0,1 | `0 .. 10` |
| `R` / `F` | Spójność (`Coh`) + / − | ±0,1 | `0 .. 10` |
| `T` / `G` | Maks. prędkość (`Spd`) + / − | ±15 | `20 .. 600` |
| `Y` / `H` | Maks. siła skrętu (`Frc`) + / − | ±15 | `10 .. 500` |
| `0` / `Backspace` | Reset parametrów | — | — |
| `ESC` | Wyjście | — | — |

### 2.4 Pasek tytułu i domyślne gatunki

Pasek tytułu (odświeżany co 0,25 s) pokazuje liczbę ryb, FPS, wybrany gatunek i jego parametry:
```text
Rybki | N=100000 | 195.7 FPS | [G1/4] R=40 Sep=1.6 Ali=1.2 Coh=1.1 Spd=200 Frc=180
```

| Gatunek | Kolor | Charakterystyka | `R` | `Sep` | `Ali` | `Coh` | `Spd` | `Frc` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1** | Cyjan | Zwarte, szybkie ławice | 40 | 1,6 | 1,2 | 1,1 | 200 | 180 |
| **G2** | Pomarańczowy | Duży zasięg, szerokie fale | 70 | 1,3 | 1,4 | 0,9 | 140 | 110 |
| **G3** | Zielony | Silna separacja, luźne grupy | 50 | 2,8 | 0,8 | 0,4 | 170 | 160 |
| **G4** | Magenta | Zwinne, szybkie skręty | 35 | 1,5 | 1,5 | 1,4 | 240 | 260 |

---

## 3. Architektura

```text
Rybki/
├── CMakeLists.txt
├── Makefile
├── dependencies/
│   ├── glad/                   # Loader OpenGL 3.3 Core
│   └── glfw/                   # Okno, kontekst OpenGL, klawiatura
├── include/
│   ├── params.h                # Stałe okna, struktura BoidParams
│   ├── boids.cuh               # Interfejs symulacji
│   ├── render.cuh              # Interfejs renderera
│   └── cuda_utils.cuh          # Makra obsługi błędów CUDA
└── src/
    ├── main.cu                 # Punkt wejścia, pętla główna, FPS
    ├── boids.cu                # Logika symulacji GPU (siatka + Boids)
    └── render.cu               # Shadery, VAO/VBO, interop / fallback
```

- **Siatka 3×3 (`boids.cu`):** w każdej klatce ryby są przydzielane do komórek siatki, sortowane na GPU (`thrust::sort_by_key`) i układane w pamięci SoA, dzięki czemu fizyka przeszukuje tylko 9 sąsiednich komórek zamiast wszystkich $N$ osobników.
- **Zapis do VBO (`render.cu`):** domyślnie CUDA zapisuje trójkąty bezpośrednio do bufora OpenGL (*interop / zero-copy*); przy braku wsparcia (np. WSL) uruchamia się tryb *fallback* kopiujący VBO przez RAM hosta.

---

## 4. Pomiary wydajności

**Środowisko:** NVIDIA GeForce RTX 5060 (8 GB VRAM), okno `1280 × 720`, 4 gatunki (ustawienia domyślne).  
**Warianty:** algorytm naiwny $O(N^2)$ vs finalna **siatka 3×3**; **Win** = CUDA–OpenGL interop (*zero-copy*), **WSL** = tryb *fallback* (kopiowanie VBO GPU → CPU → OpenGL).

| $N$ | Naiwna Win [FPS] | Naiwna WSL [FPS] | Siatka Win [FPS] | Siatka WSL [FPS] | Siatka vs Naiwna (Win) | Interop vs Fallback (Siatka) |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 50k | 75,0 | 60,5 | — | — | — | — |
| 60k | 55,0 | 48,6 | — | — | — | — |
| 70k | 41,0 | 38,2 | — | — | — | — |
| 80k | 33,9 | 29,0 | — | — | — | — |
| 85k | 31,0 | 27,9 | **248,3** | 110,5 | 8,0× (+701%) | +125% |
| 90k | 28,1 | 24,6 | **240,6** | 119,9 | 8,6× (+756%) | +101% |
| 100k | 23,8 | 20,8 | **195,7** | 108,7 | 8,2× (+722%) | +80% |
| 200k | 6,7 | 6,4 | **62,5** | 46,6 | 9,3× (+833%) | +34% |
| 250k | — | — | **38,9** | 32,4 | — | +20% |
| 300k | — | — | **31,6** | 26,7 | — | +18% |
| 500k | — | — | **14,7** | 13,9 | — | +6% |

### Wnioski

- Siatka 3×3 przyspieszyła symulację średnio o ~753% na Windows (od +701% do +833%), podnosząc próg 30 FPS z ok. 85 tys. do 300 tys. ryb na Windows (i 250 tys. na WSL).
- Tryb interop (zero-copy) eliminuje kopiowanie VBO przez RAM (oszczędność ok. 4–6 ms/klatkę). Po optymalizacji siatką daje to +80% do +125% FPS dla 85–100 tys. ryb. Jednak przy 500 tys. ponownie dominuje koszt fizyki, więc przewaga maleje do +6%.
- Obserwacja: przy 300–500 tys. ryb, gdy duże grupy zbijają się w bardzo gęste skupiska w kilku komórkach, obserwuje się chwilowe spadki FPS o ~50%.
