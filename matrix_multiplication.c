#include <stdio.h>
#include <stdlib.h>
#include <omp.h>  // OpenMP library

// Function to initialize matrix with random numbers (flat 1-D storage)
void initialize_matrix(int N, int *matrix) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            matrix[i * N + j] = rand() % 10;  // Numbers 0–9
}

// Function to multiply matrices serially (flat 1-D storage)
void serial_multiply(int N, int *A, int *B, int *C) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            C[i * N + j] = 0;
            for (int k = 0; k < N; k++)
                C[i * N + j] += A[i * N + k] * B[k * N + j];
        }
}

// Function to multiply matrices in parallel using OpenMP (flat 1-D storage)
void parallel_multiply(int N, int *A, int *B, int *C) {
    #pragma omp parallel for
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            C[i * N + j] = 0;
            for (int k = 0; k < N; k++)
                C[i * N + j] += A[i * N + k] * B[k * N + j];
        }
}

void save_matrix_to_file(const char *filename, int N, int *A, int *B) {
    FILE *f = fopen(filename, "w");
    if (!f) {
        printf("Error opening file!\n");
        return;
    }

    fprintf(f, "%d\n", N);  // Save size first

    // Save Matrix A
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            fprintf(f, "%d ", A[i*N + j]);

    fprintf(f, "\n");

    // Save Matrix B
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            fprintf(f, "%d ", B[i*N + j]);

    fclose(f);
}


int main() {
    int N;
    printf("Enter matrix size N: ");
    if (scanf("%d", &N) != 1 || N <= 0) {
        fprintf(stderr, "Invalid matrix size\n");
        return 1;
    }

    int *A = malloc((size_t)N * N * sizeof(int));
    int *B = malloc((size_t)N * N * sizeof(int));
    int *C_serial = malloc((size_t)N * N * sizeof(int));
    int *C_parallel = malloc((size_t)N * N * sizeof(int));
    if (!A || !B || !C_serial || !C_parallel) {
        fprintf(stderr, "Memory allocation failed\n");
        free(A); free(B); free(C_serial); free(C_parallel);
        return 1;
    }

    // Initialize matrices
    initialize_matrix(N, A);
    initialize_matrix(N, B);

    // --- Serial Multiplication ---
    double start = omp_get_wtime();
    serial_multiply(N, A, B, C_serial);
    double end = omp_get_wtime();
    printf("Serial execution time: %f seconds\n", end - start);

    // --- Parallel Multiplication ---
    start = omp_get_wtime();
    parallel_multiply(N, A, B, C_parallel);
    end = omp_get_wtime();
    printf("Parallel execution time: %f seconds\n", end - start);

    // Optional: Verify correctness
    /*
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            if (C_serial[i * N + j] != C_parallel[i * N + j])
                printf("Mismatch at %d,%d\n", i, j);
    */
   save_matrix_to_file("matrix.txt", N, A, B);


    free(A);
    free(B);
    free(C_serial);
    free(C_parallel);

    return 0;
}