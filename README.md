# Zadanie 1.4 - Rybki
---
## 1. Cel i założenia funkcjonalne
Wizualizacja ławicy ryb 2d opierając się na klasycznym modelu Boids Craiga Reynoldsa.
#### Założenia:
- Każda ryba reprezentowana jako trójkąt w przestrzeni o rozdzielczości 1280x720
- Liczba ryb N stała w trakcie działania programu
- Sterowanie symulacją w czasie rzeczywistym
- Obsługa 4 różnych gatunków ryb (dodatkowo)
- Generowanie grafiki za pomocą API OpenGL

## 2. Architektura oraz podział CPU-GPU
#### 2.1 Struktura projektu
```text
├── Rybki
│   ├── dependencies
│   │   ├── glad      # Ładowanie funkcji OpenGL
│   │   └── glfw      # Tworzenie okna i obsługa OpenGL
│   └── src
│       ├── boids.cu
│       ├── boids.cuh
│       ├── main.cu
│       ├── params.h
│       ├── render.cu
│       └── render.cuh
└── CMakeLists.txt
```
#### 2.2 Podział zadań między CPU a GPU
| **Warstwa** | **pliki** | **zadania** |
| --- | --- | --- |
| CPU | main.cu | Inicjalizacja okna (GLFW) i biblioteki OpenGL, parsowanie argumentów startowych (N ryb, liczba gatunków), alokacja i zwalnianie pamięci na GPU, obsługa zdarzeń klawiatury, sterowanie główną pętlą programu. |
| GPU | boids.cu<br><br><br><br><br>render.cu | Kernel 1: inicjalizacja losowych pozycji i prędkości ryb<br>Kernel 2: równoległe wyznaczanie sąsiedztwa i sił sterujących dla wszystkich ryb, obliczenia matematyczne  ruchu oraz generowanie geometrii strzałek bezpośrednio do bufora wierzchołków.<br><br>Zarządzanie obiektami VAO i VBO, kompilacja programów cieniujących GLSL (Vertex i Fragment Shader), współdzielenie bufora z CUDA oraz rasteryzacja trójkątów na ekranie. |
#### 2.3 Przepływ danych w pojedynczej klatce (pętla główna)
1. **CPU** sprawdza zdarzenia wejścia i oblicza krok czasowy.
2. Jeśli symulacja nie jest wstrzymana, **CPU** zleca zmapowanie bufora wierzchołków OpenGL do przestrzeni adresowej CUDA. 
3. **GPU** uruchamia kernel, który aktualizuje stan wszystkich ryb i zapisuje nowe współrzędne wierzchołków bezpośrednio pod wskaźnik `d_vbo_ptr`. 
4. W tym kernelu ryby czytają dane pozostałych, wybierają te, które są dla nich sąsiednie (w zasięgu wzroku) i korygują swój ruch zgodnie z parametrami gatunkowymi (separacja, wyrównanie, spójność). Planowana optymalizacja opisana w 4.3.
5. **CPU** zwalnia mapowanie bufora i zleca OpenGL wyrenderowanie klatki.

# 3. Struktury danych
#### 3.1 SoA danych ryb
Stan populacji przechowywany jest w pięciu tablicach w pamięci GPU o rozmiarze N:
- `float* d_pos_x`, `float* d_pos_y` — współrzędne położenia ryb w przestrzeni 2D,
- `float* d_vel_x`, `float* d_vel_y` — składowe wektorów prędkości ryb,
- `int* d_species` — identyfikator gatunku każdego osobnika (wartość z przedziału `0 .. num_species - 1`).
#### 3.2 Struktura dla gatunków
Parametry sterujące zachowaniem gatunku zgrupowane w jedną strukturę
```C++
struct BoidParams {
    float perception_radius; // promień wzroku ryby
    float sep_weight;        // waga siły separacji
    float ali_weight;        // waga siły wyrównania kierunku
    float coh_weight;        // waga siły spójności
    float max_speed;         // maksymalna prędkość poruszania się
    float max_force;         // maksymalna siła skrętu
};
```
#### 3.3 Dane geometryczne (VBO z OpenGL - *Vertex Buffer Object*)
Dane fizyczne oddzielone od geometrii renderowania. VBO przechowuje wyłącznie dane potrzebne shaderom:
- Ryba = trójkąt = 3 wierzchołki.  Jeden wierzchołek opisują 3 liczby typu float: 
	pozycja `(a_pos.x, a_pos.y)`
	identyfikator gatunku `a_species`
- Łącznie na jednego osobnika przypada $3 \times 3 = 9$ wartości float, więc cały bufor VBO ma rozmiar $9 \cdot N \cdot \text{sizeof(float)}$. Konfigurację odczytu VBO przechowuje VAO (*Vertex Array Object*).

# 4. Operacje na karcie graficznej
#### 4.1 Podział na bloki/ wątki
- 1 wątek = 1 ryba
- Rozmiar bloku: 256
- Liczba bloków: ⌈N / 256⌉
#### 4.2 Podział pamięci
- **Pamięć globalna:** Tablice stanu (`d_pos_x`, `d_pos_y`, `d_vel_x`, `d_vel_y`, `d_species`), stan generatorów liczb losowych `curandState` oraz współdzielony bufor wierzchołków VBO.
-  **Pamięć stała:** Tablica parametrów wszystkich gatunków - niewielka, w dedykowanej pamięci podręcznej SM.
- **Rejestry wątków:** Lokalna pozycja i prędkość rozpatrywanej ryby, wektory sił oraz licznik sąsiadów.
#### 4.3 Optymalizacja sąsiedztwa 
Planowany podział mapy na siatkę kwadratów o dł. krawędzi równej promieniowi widzenia ryby.
- Przed krokiem, każda ryba otrzymuje numer kwadratu w którym się znajduje, następnie tablice osobników są sortowane według tego numeru (`thrust::sort_by_key`).
- Ryba wówczas nie musi szukać swoich sąsiadów wśród wszystkich osobników - patrzy jedynie na swój kwadrat i te dookoła.
- Realizacja poprzez 2 nowe kernele:
	- Kernel 1: oblicza nr kwadratu, w którym znajduje się ryba dla każdego osobnika
	- Kernel 2: gdy ryby będą posortowane ze względu na nr kwadrat, patrzy od którego do którego indeksu ryb jest który kwadrat i zapisuje ich granice
#### 4.4 Współdzielenie pamięci przez CUDA i OpenGL
Bufor wierzchołków OpenGL (VBO) jest rejestrowany w środowisku CUDA podczas inicjalizacji programu (`render_init`). Dzięki temu obliczenia fizyki (CUDA) oraz renderowanie grafiki (OpenGL) operują na tym samym obszarze pamięci, co eliminuje kopiowanie danych między GPU a RAM procesora.
