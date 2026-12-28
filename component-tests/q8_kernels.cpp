// Q8_0 kernels on the real dense weights (qkv_gate, ssm_out, attn_q, attn_output): 256-bit, 512-bit one row, 512-bit four rows, and read only.
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include "qwen25_gguf_tokenizer.hpp"
#include "new/q8_avx512.hpp"
using namespace n100;
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Mat { const uint8_t *p; int M, K; };
int main(int c, char **v) {
    setenv("DEE_Q8", "0", 1);   // so that gemv_q8_0_vnni uses the original kernel
    const int nt = atoi(v[2]), N = atoi(v[3]);
    GgufModelFile f; f.open_and_parse(v[1]);
    std::vector<Mat> A; double by = 0;
    for (int l = 0; l < 40; ++l) for (const char *n : {"attn_qkv_gate", "ssm_out", "attn_q", "attn_output"}) {
        const std::string s = "blk." + std::to_string(l) + "." + n + ".weight";
        auto it = f.tensors.find(s); if (it == f.tensors.end() || it->second.type != 8) continue;
        Mat m{f.tensor_ptr(s), int(it->second.dims[1]), int(it->second.dims[0])}; A.push_back(m); by += double(m.M) * m.K / 32 * 34;
    }
    std::mt19937 g(1); std::normal_distribution<float> nd; std::vector<float> x(16384), y0(65536), y(65536); for (auto &e : x) e = nd(g);
    volatile long sink = 0; int n_diff = 0;
    auto read_only = [&](const Mat &m) { long s = 0; const std::size_t B = std::size_t(m.M) * m.K / 32 * 34;
        #pragma omp parallel num_threads(nt) reduction(+ : s)
        { const int t = omp_get_thread_num(); __m512i a = _mm512_setzero_si512(); for (std::size_t i = B / 64 * t / nt * 64; i + 64 <= B / 64 * (t + 1) / nt * 64; i += 64) a = _mm512_add_epi64(a, _mm512_loadu_si512(m.p + i)); s += _mm512_reduce_add_epi64(a); }
        sink = sink + s; };
    auto run = [&](int k, const Mat &m, float *o) { if (k == 9) read_only(m); else if (k == 0) gemv_q8_0_vnni(m.p, x.data(), o, m.M, m.K, nt); else gemv_q8_0_512(m.p, x.data(), o, m.M, m.K, nt, k); };
    for (auto &m : A) { run(0, m, y0.data()); for (int k : {1, 4}) { run(k, m, y.data()); n_diff += memcmp(y0.data(), y.data(), m.M * 4) != 0; } }
    printf("%2d threads | %zu matrices, %.0f MB, bit differences: %d |", nt, A.size(), by / 1e6, n_diff);
    std::vector<double> T[10];
    for (int r = 0; r < N; ++r) for (int k : {0, 1, 4, 9}) { double t = ms(); for (auto &m : A) run(k, m, y.data()); T[k].push_back(ms() - t); }
    for (int k : {0, 1, 4, 9}) { std::sort(T[k].begin(), T[k].end()); double t = T[k][N / 2]; printf(" %s %.2f ms %.1f GB/s |", k == 0 ? "256" : k == 1 ? "512x1" : k == 4 ? "512x4" : "read only", t, by / 1e6 / t); }
    // in cache: 8 rows repeated, one thread
    const Mat &m = A[0]; const double b8 = 8.0 * m.K / 32 * 34; BlockQ8_0 q[512]; X512 x5[256]; quantize_row_q8_0_fast(x.data(), q, m.K); x512_from(q, x5, m.K);
    printf(" in cache, per core:");
    for (int k : {0, 1, 4}) { double t = ms(); const int R = 40000; for (int r = 0; r < R; ++r) { if (k) rows_q8_512(m.p, x5, y.data(), 0, 8, m.K, k); else for (int i = 0; i < 8; ++i) y[i] = vec_dot_q8_0_q8_0_vnni(m.p + i * (b8 / 8 > 0 ? size_t(b8 / 8) : 0), q, m.K); asm volatile("" ::: "memory"); } printf(" %.1f", b8 * R / 1e6 / (ms() - t)); }
    printf(" GB/s\n");
}
