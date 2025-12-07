// ==============================================================================
// ASSIGNMENT: SE3082 - Parallel Programming
// IMPLEMENTATION: OpenMP (Shared Memory) Matrix Multiplication
// STUDENT NAME: M A L R Karunasekara
// STUDENT ID: IT23564032
//
// DESCRIPTION:
// Implements a matrix multiplication (C = A * B) using OpenMP for shared memory 
// parallelism on the CPU. Uses Row Striping (parallelizing the outermost loop).
// ==============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <omp.h> // REQUIRED for OpenMP parallelization and timing

#define N 2048 // Matrix size N=2048 required for assignment
#define VALUE 1.0f

/**
 * @brief Allocates and initializes square matrices A and B (with VALUE), 
 * and initializes result matrix C to 0.
 */
void initialize_matrices(float **A, float **B, float **C) {
    long size_sq = (long)N * N;
    
    // Allocate Host memory (Shared memory accessible by all threads)
    *A = (float*)malloc(size_sq * sizeof(float));
    *B = (float*)malloc(size_sq * sizeof(float));
    *C = (float*)malloc(size_sq * sizeof(float));
    
    // Check for memory allocation failure (critical for large N)
    if (*A == NULL || *B == NULL || *C == NULL) {
        perror("Failed to allocate memory");
        exit(EXIT_FAILURE);
    }

    // Initialize A and B with VALUE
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
    // Expected result: N * VALUE * VALUE (e.g., 2048 * 1.0 * 1.0 = 2048)
    float expected = (float)N * VALUE * VALUE;
    int errors = 0;
    
    // Optional: Use OpenMP for a faster check if N is large.
    // The reduction clause safely sums 'errors' across threads.
    #pragma omp parallel for reduction(+:errors)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            // Allow for a small floating point error tolerance (epsilon)
            if (C[i * N + j] < expected - 0.001f || C[i * N + j] > expected + 0.001f) {
                // Limit error printing to keep output clean and fast
                if (errors < 5) {
                    // printf statements inside parallel regions must be used carefully, but acceptable here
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

/**
 * @brief OpenMP Parallel Matrix Multiplication (Row Striping)
 * @param A Matrix A (Input)
 * @param B Matrix B (Input)
 * @param C Matrix C (Output)
 */
void matrix_multiply_omp(float *A, float *B, float *C) {
    // Parallelize the outermost loop (i) for row-level work distribution (Row Striping).
    // OpenMP automatically handles load balancing across threads.
    #pragma omp parallel for 
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                // C[i][j] += A[i][k] * B[k][j]
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

int main(int argc, char *argv[]) {
    // --- Thread Setup ---
    // Read the number of threads from command line, default to 4 if not specified
    int num_threads = (argc > 1) ? atoi(argv[1]) : 4;
    if (num_threads <= 0) num_threads = 4;
    // Set the number of threads for the OpenMP parallel regions
    omp_set_num_threads(num_threads);

    float *A, *B, *C;
    double start_time, end_time, elapsed_time;

    initialize_matrices(&A, &B, &C);
    
    printf("Starting OpenMP Matrix Multiplication (N=%d) with %d threads...\n", N, num_threads);

    // --- Timing and Execution ---
    
    // Use OpenMP's high-resolution wall clock timer for accuracy
    start_time = omp_get_wtime();
    matrix_multiply_omp(A, B, C); // Call the parallel function
    end_time = omp_get_wtime();
    
    elapsed_time = end_time - start_time;
    
    // --- Output and Cleanup ---
    
    printf("OpenMP Time: %.4f seconds\n", elapsed_time);
    check_result(C);

    // Free all shared memory allocated
    free(A); free(B); free(C);
    return 0;
}