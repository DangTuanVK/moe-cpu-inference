/* Memory read bandwidth. Each thread sums its own array (6 GB in total), reading S streams in parallel (S = 1, 4, 8, 16);
   prints the fastest of 4 runs for each S.
   gcc -O3 -march=native -fopenmp memory_bandwidth.c -o memory_bandwidth
   Run each thread count separately, with one thread pinned per core: OMP_PROC_BIND=close OMP_PLACES="{0}:$t:2" ./memory_bandwidth $t */
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512F__
typedef __m512i vec;
#define ZERO _mm512_setzero_si512
#define ADD _mm512_add_epi64
#define LOAD(p) _mm512_load_si512(p)
#define SUM _mm512_reduce_add_epi64
enum { W = 64 };
#else
typedef __m256i vec;
#define ZERO _mm256_setzero_si256
#define ADD _mm256_add_epi64
#define LOAD(p) _mm256_load_si256((const __m256i *)(p))
static long long SUM(__m256i v) { long long a[4]; _mm256_storeu_si256((__m256i *)a, v); return a[0] + a[1] + a[2] + a[3]; }
enum { W = 32 };
#endif
int main(int argc, char **argv) {
    int t = argc > 1 ? atoi(argv[1]) : 1, ss[] = {1, 4, 8, 16}; size_t n = (6ULL << 30) / t / 4096 * 4096; char *p[64]; long long checksum = 0;
    #pragma omp parallel num_threads(t)
    { int k = omp_get_thread_num(); p[k] = aligned_alloc(4096, n); memset(p[k], 1, n); }
    printf("%2d threads, GB/s:", t);
    for (int i = 0; i < 4; i++) {
        int S = ss[i]; double fastest = 1e9;
        for (int r = 0; r < 4; r++) {
            double a = omp_get_wtime(); long long s = 0;
            #pragma omp parallel num_threads(t) reduction(+ : s)
            {
                char *q = p[omp_get_thread_num()]; size_t b = n / S; vec v = ZERO();
                for (size_t j = 0; j < b; j += W)
                    for (int c = 0; c < S; c++) v = ADD(v, LOAD(q + c * b + j));
                s += SUM(v);
            }
            a = omp_get_wtime() - a; if (a < fastest) fastest = a; checksum += s;
        }
        printf("  %d streams %.1f", S, n * (double)t / fastest / 1e9);
    }
    printf("  (check %lld)\n", checksum);
}
