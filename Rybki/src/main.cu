
#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <cuda_runtime.h>
#include <cstdio>

__global__ void testCUDA(int* result)
{
    *result = 12345;
}

int main()
{
    // 1. Test CUDA
    int* d_result = nullptr;
    int h_result = 0;

    cudaError_t err = cudaMalloc(&d_result, sizeof(int));
    if (err != cudaSuccess)
    {
        printf("CUDA malloc error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    testCUDA << <1, 1 >> > (d_result);

    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        printf("CUDA kernel error: %s\n", cudaGetErrorString(err));
        cudaFree(d_result);
        return 1;
    }

    err = cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);

    if (err != cudaSuccess)
    {
        printf("CUDA copy error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("CUDA OK! Result: %d\n", h_result);

    // 2. Inicjalizacja GLFW
    if (!glfwInit())
    {
        printf("GLFW initialization failed!\n");
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(
        800, 600, "CUDA + OpenGL + GLFW test", nullptr, nullptr
    );

    if (!window)
    {
        printf("GLFW window creation failed!\n");
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);

    // 3. Inicjalizacja GLAD
    if (!gladLoadGL((GLADloadfunc)glfwGetProcAddress))
    {
        printf("GLAD initialization failed!\n");
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    printf("OpenGL OK! Version: %s\n", glGetString(GL_VERSION));

    // 4. Pętla renderująca
    while (!glfwWindowShouldClose(window))
    {
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            glfwSetWindowShouldClose(window, true);
          
        glClearColor(0.0f, 0.7f, 0.7f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // 5. Sprzątanie
    glfwDestroyWindow(window);
    glfwTerminate();

    printf("Application finished successfully!\n");

    return 0;
}
