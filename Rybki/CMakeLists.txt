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

# ---- OpenGL & CUDA Toolkit ----
find_package(OpenGL REQUIRED)
find_package(CUDAToolkit REQUIRED)

# ---- Główny program ----
# gl.c w tym samym targecie sprawia, że generator Visual Studio tworzy również
# sekcję <ClCompile><AdditionalIncludeDirectories> wymaganą przez IntelliSense dla plików .cu
add_executable(rybki
    src/main.cu
    src/boids.cu
    src/render.cu
    dependencies/glad/src/gl.c
    include/params.h
    include/boids.cuh
    include/render.cuh
    include/cuda_utils.cuh
)

source_group("Header Files" FILES
    include/params.h
    include/boids.cuh
    include/render.cuh
    include/cuda_utils.cuh
)

target_include_directories(rybki PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/dependencies/glad/include
    ${CMAKE_CURRENT_SOURCE_DIR}/dependencies/glfw/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(rybki PRIVATE
    glfw
    OpenGL::GL
    CUDA::cudart
    ${CMAKE_DL_LIBS}
)

if(MSVC)
    # Thrust/CCCL w CUDA 13+ wymaga nowego preprocesora MSVC (/Zc:preprocessor)
    target_compile_options(rybki PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    )
endif()

set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT rybki)
