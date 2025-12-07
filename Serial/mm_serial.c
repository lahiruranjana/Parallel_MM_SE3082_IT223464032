// ==============================================================================
// ASSIGNMENT: SE3082 - Parallel Programming
// IMPLEMENTATION: Serial (Baseline) Matrix Multiplication
// STUDENT NAME: M A L R Karunasekara
// STUDENT ID: IT23564032
// DESCRIPTION:
// Implements the standard, single-threaded O(N^3) matrix multiplication (C = A * B).
// This execution time establishes the baseline (T_serial) for all speedup calculations.
// ==============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <time.h> // Standard C library for CPU clock timing
#include <math.h> // For absolute value and floating-point comparison

#define N 2048 // Matrix size N=2048 required for assignment
#define VALUE 1.0f
#define EXIT_FAILURE 1

/**
 * @brief Helper function to get current CPU time in seconds.
 * @return Current time in seconds.
 */
double get_time() {
    return (double)clock() / CLOCKS_PER_SEC;
}

/**
 * @brief Allocates and initializes square matrices A and B (with VALUE), 
 * and initializes result matrix C to 0.
 */
void initialize_matrices(float **A, float **B, float **C) {
    long size_sq = (long)N * N;
    *A = (float*)malloc(size_sq * sizeof(float));
    *B = (float*)malloc(size_sq * sizeof(float));
    *C = (float*)malloc(size_sq * sizeof(float));
    
    // Check for memory allocation failure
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
 * @brief Standard O(N^3) Matrix Multiplication (i-j-k loop order).
 * @param A Matrix A (Input)
 * @param B Matrix B (Input)
 * @param C Matrix C (Output)
 */
void matrix_multiply_serial(float *A, float *B, float *C) {
    // Outer loops iterate over the resulting matrix C (rows i, columns j)
    for (int i = 0; i < N; i++) { // Row of C (and A)
        for (int j = 0; j < N; j++) { // Column of C (and B)
            float sum = 0.0f;
            // Inner loop computes the dot product of A's row i and B's column j
            for (int k = 0; k < N; k++) { 
                // C[i][j] += A[i][k] * B[k][j]
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

/**
 * @brief Verification function: checks if all elements are approximately N * VALUE * VALUE.
 * Adjusts for potential floating-point precision errors.
 * @param C Pointer to the resulting host matrix.
 */
void check_result(float *C) {
    float expected = (float)N * VALUE * VALUE;
    float tolerance = 0.001f; // Allow small floating-point error
    int errors = 0;

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            // Check if the absolute difference is greater than the allowed tolerance
            if (fabs(C[i * N + j] - expected) > tolerance) {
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

// --- Main Execution Function ---

int main() {
    float *A, *B, *C;
    
    initialize_matrices(&A, &B, &C);

    printf("Starting Serial Matrix Multiplication (N=%d)...\n", N);
    
    // Start timing
    double start_time = get_time();
    
    // Execute the core computation
    matrix_multiply_serial(A, B, C);
    
    // End timing
    double end_time = get_time();
    double elapsed_time = end_time - start_time;
    
    // Output time and verify
    printf("Serial Time: %.4f seconds\n", elapsed_time);
    check_result(C);

    // Cleanup
    free(A); free(B); free(C);
    return 0;
}