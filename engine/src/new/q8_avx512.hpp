// Copyright 2026 Đặng Minh Tuấn
// SPDX-License-Identifier: Apache-2.0
// New file, not part of the original dynamic-engram-engine, whose functions it uses; see CHANGES.md.
#pragma once
// Q8_0 x Q8_0 with AVX-512 VNNI, bit-identical to vec_dot_q8_0_q8_0_vnni:
// the lower half of the register holds accumulator acc0 (even blocks), the upper half acc1 (odd blocks).
#include "kernel_gguf_qk.hpp"
#include <cstdlib>
#include <omp.h>
// DEE_NO_AVX512 (compile-time) selects the 256-bit code on a CPU that has AVX-512, to test the path used on other CPUs.
#if !defined(DEE_NO_AVX512) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#define DEE_HAS_AVX512 1
namespace n100 {
struct X512 { __m512i ax; __mmask64 neg; float d0, d1; };   // two input blocks

inline void x512_from(const BlockQ8_0 *q, X512 *o, int K) noexcept {
    for (int b = 0; b < K / 32; b += 2) {
        auto two = [&](const void *p, const void *r) { return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)p)), _mm256_loadu_si256((const __m256i *)r), 1); };
        o[b / 2] = {two(q[b].aqs, q[b + 1].aqs), _mm512_movepi8_mask(two(q[b].qs, q[b + 1].qs)), q[b].d, q[b + 1].d};
    }
}

// R rows at a time (R = 1 or 4); K must be a multiple of 64.
template <int R>
inline void dot_q8_512(const uint8_t *row, std::size_t rb, const X512 *x, float *y, int K) noexcept {
    const __m512i m127 = _mm512_set1_epi8(-127), zero = _mm512_setzero_si512();
    __m512 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
    for (int b = 0; b < K / 64; ++b) {
        const X512 &xb = x[b];
        #pragma GCC unroll 4
        for (int r = 0; r < R; ++r) {
            const uint8_t *p = row + r * rb + static_cast<std::size_t>(b) * 68;
            uint16_t h0, h1; std::memcpy(&h0, p, 2); std::memcpy(&h1, p + 34, 2);
            __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(p + 2))), _mm256_loadu_si256((const __m256i *)(p + 36)), 1);
            w = _mm512_max_epi8(w, m127);
            w = _mm512_mask_sub_epi8(w, xb.neg, zero, w);
            const __m512 s = _mm512_mask_broadcastss_ps(_mm512_set1_ps(_cvtsh_ss(h0) * xb.d0), 0xFF00, _mm_set_ss(_cvtsh_ss(h1) * xb.d1));
            acc[r] = _mm512_fmadd_ps(s, _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, xb.ax, w)), acc[r]);
        }
    }
    for (int r = 0; r < R; ++r) y[r] = hsum256_ps_qk(_mm256_add_ps(_mm512_castps512_ps256(acc[r]), _mm512_extractf32x8_ps(acc[r], 1)));
}

// DEE_Q8: 0 = original kernel, 1 = 512-bit, one row, 4 = 512-bit, four rows. Unset (-1): 4 for batches of 16 or more tokens, otherwise 0.
inline int q8_mode() { static const int k = [] { const char *e = std::getenv("DEE_Q8"); return e ? std::atoi(e) : -1; }(); return k; }

inline void rows_q8_512(const uint8_t *w, const X512 *x, float *y, int a, int b, int K, int mode) noexcept {
    const std::size_t rb = static_cast<std::size_t>(K / 32) * Q8_0_BLOCK_BYTES;
    int m = a;
    if (mode == 4) for (; m + 4 <= b; m += 4) dot_q8_512<4>(w + m * rb, rb, x, y + m, K);
    for (; m < b; ++m) dot_q8_512<1>(w + m * rb, rb, x, y + m, K);
}

inline void gemv_q8_0_512(const uint8_t *w, const float *x, float *y, int M, int K, int nt, int mode) {
    BlockQ8_0 q[512]; X512 x5[256];
    quantize_row_q8_0_fast(x, q, K);
    x512_from(q, x5, K);
    #pragma omp parallel num_threads(nt) if (nt > 1 && M >= 16)
    {
        const int t = omp_get_thread_num(), n = omp_get_num_threads();
        rows_q8_512(w, x5, y, int(long(M) * t / n), int(long(M) * (t + 1) / n), K, mode);
    }
}
inline bool gemv_q8_0_try_512(const uint8_t *w, const float *x, float *y, int M, int K, int nt) {
    const int k = q8_mode();
    if (k <= 0 || K % 64 || K > 16384) return false;
    gemv_q8_0_512(w, x, y, M, K, nt, k);
    return true;
}
} // namespace n100
#else
// Without AVX-512 the original 256-bit row kernels are used everywhere; q8_mode() = 0 keeps callers away from rows_q8_512.
namespace n100 {
struct X512 {};
inline void x512_from(const BlockQ8_0 *, X512 *, int) noexcept {}
inline int q8_mode() { return 0; }
inline void rows_q8_512(const uint8_t *, const X512 *, float *, int, int, int, int) noexcept { std::abort(); }
inline bool gemv_q8_0_try_512(const uint8_t *, const float *, float *, int, int, int) { return false; }
} // namespace n100
#endif
