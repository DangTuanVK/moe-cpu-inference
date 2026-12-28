// Two ways to run the MoE block of dee --native on the real weights, with the kernels of the engine:
//   A = original engine: one parallel region per matrix product (28 regions per layer)
//   B = merged: one region for the router and one for the nine experts, with two barriers inside
// Each "token" selects 8 of 256 experts at random in each layer; A and B receive the same input and the outputs are compared byte by byte.
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "qwen25_gguf_tokenizer.hpp"
#include "kernel_gguf_qk.hpp"
#include "qwen4_kernels.hpp"
using namespace n100;
static constexpr int NL = 40, D = 2048, H = 512, NE = 256, K8 = 8;
static double ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct W { const uint8_t *p; uint32_t t; std::size_t stride; };
struct Layer { W g, u, d, sg, su, sd; std::vector<uint8_t> router; };

// Quantised input: blocks of 32 for all types, blocks of 256 for Q6_K (as in the engine).
struct Xq { alignas(64) BlockQ8_0 a[D / 32]; BlockQ8K k[D / 256]; };
static void quant(const float *x, Xq &q, int n, bool need32, bool need256) {
    if (need32) quantize_row_q8_0_fast(x, q.a, n);
    if (need256) quantize_row_q8_k(x, q.k, n);
}
static void rows(const W &w, int e, const Xq &q, float *y, int m0, int m1, int n) {
    const std::size_t rb = ggml_row_bytes(w.t, n);
    const uint8_t *b = w.p + e * w.stride;
    switch (w.t) {
    case 8:  for (int m = m0; m < m1; ++m) y[m] = vec_dot_q8_0_q8_0_vnni(b + m * rb, q.a, n); break;
    case 12: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q4_k_q8_0_vnni(b + m * rb, q.a, n); break;
    case 13: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q5_k_q8_0_vnni(b + m * rb, q.a, n); break;
    case 14: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q6_k_q8_k_vnni(b + m * rb, q.k, n); break;
    case 23: for (int m = m0; m < m1; ++m) y[m] = vec_dot_iq4_xs_q8_0_vnni(b + m * rb, q.a, n); break;
    default: std::fprintf(stderr, "type %u is not supported\n", w.t); std::abort();
    }
}

static void moe_A(const Layer &L, const float *x, const int *e, const float *w, float sg, float *acc, float *rl, int nt) {
    static float g[H], u[H], mid[H], o[D];
    gemv_q8_0_fp32_exact(L.router.data(), x, rl, NE, D, nt);
    gemv_ggml_avx2(L.sg.p, L.sg.t, x, g, H, D, nt);
    gemv_ggml_avx2(L.su.p, L.su.t, x, u, H, D, nt);
    for (int i = 0; i < H; ++i) mid[i] = q4_silu(g[i]) * u[i];
    gemv_ggml_avx2(L.sd.p, L.sd.t, mid, o, D, H, nt);
    for (int i = 0; i < D; ++i) acc[i] = sg * o[i];
    for (int k = 0; k < K8; ++k) {
        gemv_ggml_avx2(L.g.p + e[k] * L.g.stride, L.g.t, x, g, H, D, nt);
        gemv_ggml_avx2(L.u.p + e[k] * L.u.stride, L.u.t, x, u, H, D, nt);
        for (int i = 0; i < H; ++i) mid[i] = q4_silu(g[i]) * u[i];
        gemv_ggml_avx2(L.d.p + e[k] * L.d.stride, L.d.t, mid, o, D, H, nt);
        const float wk = w[k];
        for (int i = 0; i < D; ++i) acc[i] += wk * o[i];
    }
}

static void moe_B(const Layer &L, const float *x, const int *e, const float *w, float sg, float *acc, float *rl, int nt) {
    static Xq xq, mq[K8 + 1];
    alignas(64) static float g[K8 + 1][H], u[K8 + 1][H], mid[K8 + 1][H], o[K8 + 1][D];
    gemv_q8_0_fp32_exact(L.router.data(), x, rl, NE, D, nt);
    quant(x, xq, D, true, L.g.t == 14 || L.u.t == 14);
    #pragma omp parallel num_threads(nt)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        // Each thread keeps a fixed range of rows, the same for all nine experts.
        const int a = H * t / n, b = H * (t + 1) / n;
        for (int k = 0; k <= K8; ++k) {
            rows(k ? L.g : L.sg, k ? e[k - 1] : 0, xq, g[k], a, b, D);
            rows(k ? L.u : L.su, k ? e[k - 1] : 0, xq, u[k], a, b, D);
            for (int i = a; i < b; ++i) mid[k][i] = q4_silu(g[k][i]) * u[k][i];
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (int k = 0; k <= K8; ++k) quant(mid[k], mq[k], H, true, (k ? L.d.t : L.sd.t) == 14);
        const int c = D * t / n, d = D * (t + 1) / n;
        for (int k = 0; k <= K8; ++k) rows(k ? L.d : L.sd, k ? e[k - 1] : 0, mq[k], o[k], c, d, H);
        for (int i = c; i < d; ++i) acc[i] = sg * o[0][i];
        for (int k = 0; k < K8; ++k) { const float wk = w[k]; for (int i = c; i < d; ++i) acc[i] += wk * o[k + 1][i]; }
    }
}

static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main(int argc, char **argv) {
    const int nt = std::atoi(argv[2]), NT = argc > 3 ? std::atoi(argv[3]) : 60;
    GgufModelFile f;
    f.open_and_parse(argv[1]);
    std::vector<Layer> L(NL);
    double bytes = 0;
    for (int l = 0; l < NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto get = [&](const char *n, int M, int K) { const std::string s = p + n; const uint32_t t = f.get_tensor(s).type; return W{f.tensor_ptr(s), t, M * ggml_row_bytes(t, K)}; };
        auto &q = L[l];
        q.g = get("ffn_gate_exps.weight", H, D); q.u = get("ffn_up_exps.weight", H, D); q.d = get("ffn_down_exps.weight", D, H);
        q.sg = get("ffn_gate_shexp.weight", H, D); q.su = get("ffn_up_shexp.weight", H, D); q.sd = get("ffn_down_shexp.weight", D, H);
        q.router.resize(NE * ggml_row_bytes(8, D));
        convert_ggml_mat_to_q8_0(f.tensor_ptr(p + "ffn_gate_inp.weight"), 0, NE, D, q.router.data(), 1);
        bytes += q.router.size() + q.sg.stride + q.su.stride + q.sd.stride + K8 * double(q.g.stride + q.u.stride + q.d.stride);
    }
    // Touch all expert pages first so that page faults are not measured.
    long s = 0;
    #pragma omp parallel for num_threads(nt) reduction(+ : s)
    for (int l = 0; l < NL; ++l)
        for (const W *w : {&L[l].g, &L[l].u, &L[l].d}) for (std::size_t i = 0; i < NE * w->stride; i += 4096) s += w->p[i];

    // Cost of opening and closing an empty parallel region, and of a barrier.
    volatile int sink = 0;
    const int R = 20000;
    double t0 = ms();
    for (int r = 0; r < R; ++r) {
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int i = 0; i < nt; ++i) { if (i < 0) sink = i; }
    }
    const double us_fj = (ms() - t0) * 1e3 / R;
    t0 = ms();
    #pragma omp parallel num_threads(nt)
    for (int r = 0; r < R; ++r) {
        #pragma omp barrier
    }
    const double us_bar = (ms() - t0) * 1e3 / R;

    std::mt19937 rng(1);
    std::normal_distribution<float> nd;
    std::vector<double> ta, tb;
    int n_diff = 0;
    std::vector<float> x(NL * D), oa(NL * D), ob(NL * D), ra(NE), rb(NE);
    std::vector<int> e(NL * K8);
    std::vector<float> w(NL * K8);
    for (int t = 0; t < NT + 4; ++t) {
        for (auto &v : x) v = nd(rng);
        for (int l = 0; l < NL; ++l) {
            std::vector<int> p(NE); for (int i = 0; i < NE; ++i) p[i] = i;
            std::shuffle(p.begin(), p.end(), rng);
            for (int k = 0; k < K8; ++k) { e[l * K8 + k] = p[k]; w[l * K8 + k] = 0.3f / (k + 1); }
        }
        for (int h = 0; h < 2; ++h) {
            const bool A = (h ^ t) & 1;   // alternate the order of A and B
            const double s0 = ms();
            for (int l = 0; l < NL; ++l)
                (A ? moe_A : moe_B)(L[l], &x[l * D], &e[l * K8], &w[l * K8], 0.7f, A ? &oa[l * D] : &ob[l * D], A ? ra.data() : rb.data(), nt);
            const double dt = ms() - s0;
            if (t >= 4) (A ? ta : tb).push_back(dt);
        }
        n_diff += std::memcmp(oa.data(), ob.data(), oa.size() * 4) != 0;
    }
    const double a = med(ta), b = med(tb);
    std::printf("%2d threads | A %6.2f ms (min %.2f) | B %6.2f ms (min %.2f) | saved %5.2f ms, speedup %.2fx | %.0f MB/token: A %.1f B %.1f GB/s | empty region %.2f us, barrier %.2f us | tokens with different bytes: %d/%d | %ld\n",
                nt, a, *std::min_element(ta.begin(), ta.end()), b, *std::min_element(tb.begin(), tb.end()), a - b, a / b, bytes / 1e6, bytes / 1e6 / a, bytes / 1e6 / b, us_fj, us_bar, n_diff, NT + 4, s & 1);
}
