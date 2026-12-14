/* CPU baseline: INT8 x INT8 -> INT32 GEMM, C = A (M x K) @ W (K x N), row-major.
 *
 * usage: gemm_c <ijk|ikj> M K N reps A.bin W.bin C.bin
 *   ijk : textbook triple loop, inner loop over k (strided W access)
 *   ikj : loop order with a unit-stride inner loop over n (vectorizable)
 * A.bin / W.bin hold int8, C.bin receives int32 (for a bit-exact check).
 * Prints one line per rep: seconds (CLOCK_MONOTONIC, compute only).
 * Accumulation uses uint32 arithmetic so overflow wraps like the hardware.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void *load(const char *path, size_t n) {
    void *p = malloc(n);
    FILE *f = fopen(path, "rb");
    if (!p || !f || fread(p, 1, n, f) != n) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    fclose(f);
    return p;
}

static void gemm_ijk(int M, int K, int N, const int8_t *A, const int8_t *W, int32_t *C) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            uint32_t acc = 0;
            for (int k = 0; k < K; k++)
                acc += (uint32_t)((int32_t)A[i * K + k] * (int32_t)W[k * N + j]);
            C[i * N + j] = (int32_t)acc;
        }
}

static void gemm_ikj(int M, int K, int N, const int8_t *A, const int8_t *W, int32_t *C) {
    uint32_t *Cu = (uint32_t *)C;
    memset(C, 0, (size_t)M * N * sizeof(int32_t));
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            int32_t a = A[i * K + k];
            const int8_t *w = &W[k * N];
            uint32_t *c = &Cu[i * N];
            for (int j = 0; j < N; j++)
                c[j] += (uint32_t)(a * (int32_t)w[j]);
        }
}

int main(int argc, char **argv) {
    if (argc != 9) { fprintf(stderr, "usage: gemm_c <ijk|ikj> M K N reps A.bin W.bin C.bin\n"); return 2; }
    int M = atoi(argv[2]), K = atoi(argv[3]), N = atoi(argv[4]), reps = atoi(argv[5]);
    int8_t *A = load(argv[6], (size_t)M * K);
    int8_t *W = load(argv[7], (size_t)K * N);
    int32_t *C = malloc((size_t)M * N * sizeof(int32_t));
    int ikj = strcmp(argv[1], "ikj") == 0;
    for (int r = 0; r < reps; r++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (ikj) gemm_ikj(M, K, N, A, W, C); else gemm_ijk(M, K, N, A, W, C);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        printf("%.9f\n", (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec));
    }
    FILE *f = fopen(argv[8], "wb");
    fwrite(C, sizeof(int32_t), (size_t)M * N, f);
    fclose(f);
    return 0;
}
