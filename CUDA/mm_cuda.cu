// ==============================================================================
// ASSIGNMENT: SE3082 - Parallel Programming
// IMPLEMENTATION: CUDA (GPU) Matrix Multiplication
// STUDENT NAME: M A L R Karunasekara
// STUDENT ID: IT23464032
//
// DESCRIPTION:
// Implements a matrix multiplication (C = A * B) on the GPU using CUDA.
// Uses CUDA events for accurate timing and a naive kernel launch configuration.
// ==============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>

// Define matrix size (N x N) and initialization value
#define N 2048 // Matrix size N=2048 required for assignment
#define VALUE 1.0f

// Macro to check for CUDA errors (essential for debugging)
#define CHECK(err) \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(EXIT_FAILURE); \
    }

// --- Helper Functions (Host-Side) ---

/**
 * @brief Allocates and initializes square matrices A and B (with VALUE), 
 * and initializes result matrix C to 0 on the Host (CPU).
 */
void initialize_matrices(float **A, float **B, float **C) {
    long size_sq = (long)N * N;
    
    // Allocate Host memory
    *A = (float*)malloc(size_sq * sizeof(float));
    *B = (float*)malloc(size_sq * sizeof(float));
    *C = (float*)malloc(size_sq * sizeof(float));
    
    if (*A == NULL || *B == NULL || *C == NULL) {
        perror("Failed to allocate host memory");
        exit(EXIT_FAILURE);
    }

    // Initialize A and B
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            (*A)[i * N + j] = VALUE;
            (*B)[i * N + j] = VALUE;
            (*C)[i * N + j] = 0.0f;
        }
    }
}

/**
 * @brief Verification function: checks if all elements of C are approximately N * VALUE * VALUE.
 * @param C Pointer to the resulting host matrix.
 */

void check_result(float *C) {
    float expected = (float)N * VALUE * VALUE;
    int errors = 0;
    
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            // Check if the value is outside the small tolerance range
            if (C[i * N + j] < expected - 0.001f || C[i * N + j] > expected + 0.001f) {
                if (errors < 5) { // Print only the first few errors
                    printf("Verification FAILED at C[%d][%d]. Expected: %.0f, Got: %.2f\n", i, j, expected, C[i * N + j]);
                }
                errors++;
            }
        }
    }
    
    if (errors == 0) {
        printf("Verification SUCCESSFUL. All elements are approximately %.0f.\n", expected);
    } else {
        printf("Verification FAILED with %d errors.\n", errors);
    }
}

// --- CUDA Kernel (Device-Side) ---

/**
 * @brief Naive Matrix Multiplication Kernel. 
 * Each thread computes one element of the resulting matrix C.
 * * @param A Matrix A (Input)
 * @param B Matrix B (Input)
 * @param C Matrix C (Output)
 * @param size The size N of the square matrices.
 */
__global__ void matrix_multiply_kernel(float *A, float *B, float *C, int size) {
    // Calculate global thread indices (row i and column j)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < size && col < size) {
        float sum = 0.0f;
        for (int k = 0; k < size; k++) {
            // C[row][col] += A[row][k] * B[k][col] (Standard MM inner loop)
            sum += A[row * size + k] * B[k * size + col];
        }
        C[row * size + col] = sum;
    }
}

// --- Main Host Function ---

int main(int argc, char *argv[]) {
    // 1. Host (CPU) memory pointers
    float *h_A, *h_B, *h_C;
    
    // 2. Device (GPU) memory pointers
    float *d_A, *d_B, *d_C;
    
    // Allocate and initialize host matrices
    initialize_matrices(&h_A, &h_B, &h_C);

    // Calculate matrix size in bytes
    size_t matrix_size = (long)N * N * sizeof(float);

    printf("Starting CUDA Matrix Multiplication (N=%d)...\n", N);

    // --- CUDA Execution Steps ---
    
    // 3. Allocate memory on the Device (GPU)
    CHECK(cudaMalloc((void**)&d_A, matrix_size));
    CHECK(cudaMalloc((void**)&d_B, matrix_size));
    CHECK(cudaMalloc((void**)&d_C, matrix_size));

    // 4. Data Transfer (Host to Device) - Transfer input matrices A and B
    CHECK(cudaMemcpy(d_A, h_A, matrix_size, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B, matrix_size, cudaMemcpyHostToDevice));

    // Define thread block and grid dimensions
    int block_size = 16; 
    dim3 dimBlock(block_size, block_size); // 16x16 threads per block = 256 threads
    dim3 dimGrid(
        (N + dimBlock.x - 1) / dimBlock.x, // Calculate grid size needed to cover N columns
        (N + dimBlock.y - 1) / dimBlock.y  // Calculate grid size needed to cover N rows
    );
    
    // Timer setup using CUDA Events for accurate timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // 5. Execute Kernel
    cudaEventRecord(start);
    matrix_multiply_kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    
    // Wait for the kernel to finish execution
    cudaEventSynchronize(stop);

    float elapsed_time_ms;
    cudaEventElapsedTime(&elapsed_time_ms, start, stop);
    
    // 6. Data Transfer (Device to Host) - Retrieve result matrix C
    CHECK(cudaMemcpy(h_C, d_C, matrix_size, cudaMemcpyDeviceToHost));
    
    // Output time and verify
    printf("CUDA Time: %.4f seconds\n", elapsed_time_ms / 1000.0f);
    check_result(h_C); // Verify host result

    // 7. Cleanup: Free all allocated memory and CUDA events
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}