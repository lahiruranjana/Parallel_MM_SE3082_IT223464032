// ==============================================================================
// ASSIGNMENT: SE3082 - Parallel Programming
// IMPLEMENTATION: MPI (Distributed Memory) Matrix Multiplication
// STUDENT NAME: M A L R Karunasekara
// STUDENT ID: IT23564032
//
// DESCRIPTION:
// Implements a matrix multiplication (C = A * B) using MPI with Row Striping.
// Matrix A is distributed row-wise (Scatter), and Matrix B is broadcast fully.
// ==============================================================================

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define N 2048 // Matrix size N=2048 required for assignment
#define VALUE 1.0f


/**
 * @brief Allocates and initializes the full square matrices A, B, and C result space.
 * NOTE: This function is only intended to run on the Root process (rank 0).
 */
void initialize_matrices(float **A, float **B, float **C) {
    long size_sq = (long)N * N;
    // Allocate full matrices on Root (rank 0)
    *A = (float*)malloc(size_sq * sizeof(float));
    *B = (float*)malloc(size_sq * sizeof(float));
    *C = (float*)malloc(size_sq * sizeof(float));
    
    if (*A == NULL || *B == NULL || *C == NULL) {
        perror("Failed to allocate memory on Root");
        exit(EXIT_FAILURE);
    }

    // Initialize A and B with VALUE
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            (*A)[i * N + j] = VALUE;
            (*B)[i * N + j] = VALUE;
            (*C)[i * N + j] = 0.0f; // C will be overwritten
        }
    }
}

/**
 * @brief Verification function: checks if all elements of C are approximately N * VALUE * VALUE.
 * NOTE: Only executed on the Root process (rank 0) after gathering the result.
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


int main(int argc, char *argv[]) {
    // Initialize MPI environment
    MPI_Init(&argc, &argv);

    int rank, size;
    // Get the rank (ID) of the current process and the total number of processes
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    float *A = NULL, *B = NULL, *C = NULL; // Full matrices on Root (rank 0)
    double start_time, end_time;

    // --- Pre-Computation Checks ---
    
    // Ensure N is divisible by the number of processes for simple row striping
    if (N % size != 0) {
        if (rank == 0) printf("Error: Matrix size N (%d) must be divisible by the number of processes (%d).\n", N, size);
        MPI_Finalize();
        return 1;
    }

    int rows_per_proc = N / size;
    long size_N_sq = (long)N * N;

    // Size of the local row blocks assigned to this process
    int local_size_a = rows_per_proc * N;
    int local_size_c = local_size_a;

    // --- Local Memory Allocation (All processes) ---
    
    // Allocate memory for local data (rows of A and C) on ALL processes
    float *local_A = (float*)malloc(local_size_a * sizeof(float));
    float *local_C = (float*)malloc(local_size_c * sizeof(float));
    // Allocate full B on ALL processes (B is needed completely by every process)
    B = (float*)malloc(size_N_sq * sizeof(float));

    if (local_A == NULL || local_C == NULL || B == NULL) {
        perror("Failed to allocate local memory");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // --- Root Process Setup (Rank 0) ---
    
    if (rank == 0) {
        // Root allocates and initializes the full A and B matrices
        initialize_matrices(&A, &B, &C);
        
        printf("Starting MPI Matrix Multiplication (N=%d) with %d processes...\n", N, size);
        start_time = MPI_Wtime(); // Start timing
    }
    
    // --- Data Distribution ---
    
    // 1. Distribution of A (Row Striping)
    // Root sends local_size_a elements (rows_per_proc rows) of A to all processes (local_A)
    MPI_Scatter(A, local_size_a, MPI_FLOAT, local_A, local_size_a, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 2. Distribution of B (Broadcast entire B to all processes)
    // Full matrix B is sent from root to all processes
    MPI_Bcast(B, size_N_sq, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // --- Local Computation (All processes) ---
    
    // 3. Local Computation (Perform standard MM on local_A rows and full B, into local_C rows)
    for (int i = 0; i < rows_per_proc; i++) { // Iterate over local rows
        for (int j = 0; j < N; j++) { // Iterate over columns of B
            float sum = 0.0f;
            for (int k = 0; k < N; k++) { // Inner product
                // local_A[i][k] * B[k][j]
                sum += local_A[i * N + k] * B[k * N + j];
            }
            local_C[i * N + j] = sum;
        }
    }

    // --- Data Collection ---
    
    // 4. Collection of C
    // Gather all local_C row blocks back into the full matrix C on the Root process (rank 0)
    MPI_Gather(local_C, local_size_c, MPI_FLOAT, C, local_size_c, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // --- Root Process Finalization ---
    
    if (rank == 0) {
        end_time = MPI_Wtime(); // End timing
        printf("MPI Time: %.4f seconds\n", end_time - start_time);
        check_result(C); 
        
        // Free memory allocated only on Root (A and final C)
        free(A); free(C);
    }

    // --- Cleanup (All processes) ---
    
    // Free local buffers allocated on all processes
    free(local_A); free(local_C); free(B);

    MPI_Finalize();
    return 0;
}