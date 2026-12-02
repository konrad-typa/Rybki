cmake_minimum_required(VERSION 3.18)
project(Rybki LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set(CMAKE_CUDA_ARCHITECTURES native)
    else()
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
endif()

# ---- GLAD (kod źródłowy lokalnie w projekcie) ----
add_library(glad STATIC
    dependencies/glad/src/gl.c
)
target_include_directories(glad PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/dependencies/glad/include
)

# ---- GLFW (kod źródłowy lokalnie w projekcie, budowany offline) ----
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
if(UNIX AND NOT APPLE)
    # X11 działa zarówno na X11, jak i przez XWayland, i nie wymaga pakietów wayland-protocols
    set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/glfw/CMakeLists.txt")
    message(FATAL_ERROR
        "Brak kodu źródłowego GLFW w dependencies/glfw/.\n"
        "Pobierz Source package GLFW (np. glfw-3.4.zip) i wypakuj jego zawartość do dependencies/glfw/."
    )
endif()

add_subdirectory(dependencies/glfw)

# ---- OpenGL ----
find_package(OpenGL REQUIRED)

# ---- Główny program ----
add_executable(rybki
    src/main.cu
    src/boids.cu
    src/render.cu
)

target_include_directories(rybki PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(rybki PRIVATE
    glad
    glfw
    OpenGL::GL
    ${CMAKE_DL_LIBS}
)
