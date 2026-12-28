// Copyright 2026 Đặng Minh Tuấn
// SPDX-License-Identifier: Apache-2.0
// New file, not part of the original dynamic-engram-engine, whose functions it uses; see CHANGES.md.
#pragma once
// The nine experts of a layer (one shared, eight selected) for the NATIVE_GGUF path, in one parallel region.
// The result is bit-identical to the original loop: same row kernels, same order of accumulation.
#include <omp.h>
#include <cstdint>
#include <cstdlib>
#include "kernel_gguf_qk.hpp"
#include "q8_avx512.hpp"
#include "qwen4_kernels.hpp"

namespace n100 {
struct MoeMat { const uint8_t *p; uint32_t t; };
struct MoeExpert { MoeMat g, u, d; };

struct MoeMerged {
    static constexpr int D = 2048, H = 512, NX = 9;
    struct Xq { alignas(64) BlockQ8_0 a[D / 32]; BlockQ8K k[D / 256]; };
    Xq xq, mq[NX];
    alignas(64) float g[NX][H], u[NX][H], mid[NX][H], o[NX][D];

    // DEE_MOE_MERGED=0 selects the original loop.
    static bool enabled() { static const bool on = [] { const char *e = std::getenv("DEE_MOE_MERGED"); return !(e && e[0] == '0'); }(); return on; }
    static bool type_ok(uint32_t t) { return t == 8 || t == 12 || t == 13 || t == 14 || t == 23; }
    static bool supported(const MoeExpert &e) { return type_ok(e.g.t) && type_ok(e.u.t) && type_ok(e.d.t); }

    static void rows(const MoeMat &w, const Xq &q, float *y, int m0, int m1, int n) {
        const std::size_t rb = ggml_row_bytes(w.t, n);
        switch (w.t) {
        case 8:  for (int m = m0; m < m1; ++m) y[m] = vec_dot_q8_0_q8_0_vnni(w.p + m * rb, q.a, n); break;
        case 12: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q4_k_q8_0_vnni(w.p + m * rb, q.a, n); break;
        case 13: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q5_k_q8_0_vnni(w.p + m * rb, q.a, n); break;
        case 14: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q6_k_q8_k_vnni(w.p + m * rb, q.k, n); break;
        case 23: for (int m = m0; m < m1; ++m) y[m] = vec_dot_iq4_xs_q8_0_vnni(w.p + m * rb, q.a, n); break;
        }
    }

    // ex[0] is the shared expert; acc = w[0]*o[0] + w[1]*o[1] + ...
    void run(const MoeExpert *ex, const float *w, const float *x, float *acc, int nt) {
        bool k32 = false, k256 = false;
        for (int k = 0; k < NX; ++k) for (uint32_t t : {ex[k].g.t, ex[k].u.t}) (t == 14 ? k256 : k32) = true;
        if (k32) quantize_row_q8_0_fast(x, xq.a, D);
        if (k256) quantize_row_q8_k(x, xq.k, D);
        #pragma omp parallel num_threads(nt) if (nt > 1)
        {
            const int t = omp_get_thread_num(), n = omp_get_num_threads();
            const int a = H * t / n, b = H * (t + 1) / n;
            for (int k = 0; k < NX; ++k) {
                rows(ex[k].g, xq, g[k], a, b, D);
                rows(ex[k].u, xq, u[k], a, b, D);
                for (int i = a; i < b; ++i) mid[k][i] = q4_silu(g[k][i]) * u[k][i];
            }
            #pragma omp barrier
            #pragma omp for schedule(static)
            for (int k = 0; k < NX; ++k) {
                if (ex[k].d.t == 14) quantize_row_q8_k(mid[k], mq[k].k, H);
                else quantize_row_q8_0_fast(mid[k], mq[k].a, H);
            }
            const int c = D * t / n, d = D * (t + 1) / n;
            for (int k = 0; k < NX; ++k) rows(ex[k].d, mq[k], o[k], c, d, H);
            for (int i = c; i < d; ++i) acc[i] = w[0] * o[0][i];
            for (int k = 1; k < NX; ++k) { const float wk = w[k]; for (int i = c; i < d; ++i) acc[i] += wk * o[k][i]; }
        }
    }
};
} // namespace n100
