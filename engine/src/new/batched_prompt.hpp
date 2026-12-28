// Copyright 2026 Đặng Minh Tuấn
// SPDX-License-Identifier: Apache-2.0
// New file, not part of the original dynamic-engram-engine, whose functions it uses; see CHANGES.md.
#pragma once
// Batched prompt processing for the NATIVE_GGUF path. Each matrix is loaded once per batch; the result is bit-identical
// to sequential forward_token calls: same row kernels, same order of accumulation, states updated in token order.
#include <algorithm>
#include <memory>
#include <vector>
#include "moe_merged.hpp"
#include "qwen4_moe_runtime.hpp"

namespace n100 {
struct BatchedPrompt {
    using RT = Qwen4MoeRuntime;
    static constexpr int BMAX = 128, D = RT::D_MODEL, HC = RT::HC_DIM, NHC = RT::HC_MULT, LR = RT::HC_LR, H = RT::MOE_INTER, NX = RT::TOP_K + 1, ROW_BLOCK = 16; // ROW_BLOCK: rows per block
    using F = std::vector<float>;
    struct Qin { std::vector<BlockQ8_0> a; std::vector<BlockQ8K> k; std::vector<X512> z; int n = 0, simd = 0; };

    RT &rt;
    F res, mix, xn, lo, inj, big, z, ba, out, blk, ple, k, v, sc, oex, acc, gn, un, hd;
    Qin qa, qb;
    double t_dense = 0, t_hc = 0, t_moe = 0, t_ple = 0, t_lm = 0;
    // Rollback: if keep = true, run() saves the state after each token of the batch.
    static constexpr int GMAX = 8;
    bool keep = false; int B_kept = 0, p_kept = 0;
    AlignedBuffer<uint16_t> S_after[GMAX - 1]; F conv_before, cur_inputs, ple_after[GMAX - 1];
    explicit BatchedPrompt(RT &r) : rt(r) {}

    static bool q8(uint32_t t) { return t == 8; }
    bool supported() const {
        if (rt.mode != Qwen4RunMode::NATIVE_GGUF || rt.user_engram_enabled || rt.capture_dflash_aux || rt.engram_prune || std::getenv("DEE_TRACE")) return false;
        for (int l = 0; l < RT::N_LAYERS; ++l) {
            const auto &L = rt.layers[l];
            if (!(q8(L.t_hc_adi) && q8(L.t_hc_au) && q8(L.t_hc_fdi) && q8(L.t_hc_fu))) return false;
            if (L.is_full_attn ? !(q8(L.t_q) && q8(L.t_k) && q8(L.t_v) && q8(L.t_o)) : !(q8(L.t_qkv_gate) && q8(L.t_ssm_out) && q8(L.t_ssm_ba))) return false;
            for (uint32_t t : {L.t_sh_g, L.t_sh_u, L.t_sh_d, L.t_exps_g, L.t_exps_u, L.t_exps_d}) if (!MoeMerged::type_ok(t)) return false;
        }
        return true;
    }

    // ---- quantise the input of one token of the batch ----
    static void prepare(Qin &q, int B, int n, bool k256) { q.n = n; q.simd = q8_mode() >= 0 ? q8_mode() : B >= 16 ? 4 : 0; q.a.resize(std::size_t(B) * n / 32); q.z.resize(std::size_t(B) * n / 64); if (k256) q.k.resize(std::size_t(B) * n / 256); }
    static void quantize(Qin &q, int b, const float *x, bool k32, bool k256) {
        const int n = q.n;
        if (k32) { quantize_row_q8_0_fast(x, &q.a[std::size_t(b) * n / 32], n); x512_from(&q.a[std::size_t(b) * n / 32], &q.z[std::size_t(b) * n / 64], n); }
        if (k256) quantize_row_q8_k(x, &q.k[std::size_t(b) * n / 256], n);
    }
    // Rows [m0, m1) of the matrix times token b.
    static void rows(const MoeMat &w, const Qin &q, int b, float *y, int m0, int m1) {
        const int n = q.n; const std::size_t rb = ggml_row_bytes(w.t, n);
        const BlockQ8_0 *a = q.a.data() + std::size_t(b) * n / 32;
        switch (w.t) {
        case 8:  if (q.simd) { rows_q8_512(w.p, &q.z[std::size_t(b) * n / 64], y, m0, m1, n, q.simd); return; }
                 for (int m = m0; m < m1; ++m) y[m] = vec_dot_q8_0_q8_0_vnni(w.p + m * rb, a, n); break;
        case 12: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q4_k_q8_0_vnni(w.p + m * rb, a, n); break;
        case 13: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q5_k_q8_0_vnni(w.p + m * rb, a, n); break;
        case 14: for (int m = m0; m < m1; ++m) y[m] = vec_dot_q6_k_q8_k_vnni(w.p + m * rb, q.k.data() + std::size_t(b) * n / 256, n); break;
        case 23: for (int m = m0; m < m1; ++m) y[m] = vec_dot_iq4_xs_q8_0_vnni(w.p + m * rb, a, n); break;
        }
    }
    // W (M rows) times the whole batch; y[b * ys + m]. Each block of ROW_BLOCK rows stays in cache and is used for all tokens.
    void multiply(const MoeMat &w, const Qin &q, float *y, std::size_t ys, int M, int B) {
        #pragma omp parallel for schedule(static) num_threads(rt.num_threads)
        for (int m0 = 0; m0 < M; m0 += ROW_BLOCK)
            for (int b = 0; b < B; ++b) rows(w, q, b, y + b * ys, m0, std::min(M, m0 + ROW_BLOCK));
    }

    void mix_batch(const float *norm, const uint8_t *dn, const uint8_t *up, int B) {   // qwen4_hc_mix for the whole batch
        const int nt = rt.num_threads; const float ih = 1.0f / static_cast<float>(NHC);
        prepare(qa, B, HC, false); prepare(qb, B, LR, false);
        #pragma omp parallel num_threads(nt)
        {
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                for (int c = 0; c < NHC; ++c) q4_rms_norm_vec(&res[b * HC + c * D], norm + c * D, &xn[b * HC + c * D], D, rt.rms_eps);
                quantize(qa, b, &xn[b * HC], true, false);
            }
            #pragma omp for schedule(static)
            for (int m0 = 0; m0 < LR + NHC; m0 += 4)
                for (int b = 0; b < B; ++b) rows({dn, 8}, qa, b, &lo[b * (LR + NHC)], m0, std::min(LR + NHC, m0 + 4));
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                float *li = &lo[b * (LR + NHC)]; alignas(32) float s[LR];
                for (int i = 0; i < LR; ++i) s[i] = q4_silu(li[i] * ih);
                for (int c = 0; c < NHC; ++c) inj[b * NHC + c] = li[LR + c] * ih;
                quantize(qb, b, s, true, false);
            }
            #pragma omp for schedule(static)
            for (int d0 = 0; d0 < D; d0 += ROW_BLOCK)
                for (int b = 0; b < B; ++b) {
                    float g[NHC][ROW_BLOCK];
                    for (int c = 0; c < NHC; ++c) rows({up + std::size_t(c * D + d0) * ggml_row_bytes(8, LR), 8}, qb, b, g[c], 0, ROW_BLOCK);
                    const float *x = &xn[b * HC];
                    for (int d = 0; d < ROW_BLOCK; ++d) {
                        float a = 0.0f;
                        for (int c = 0; c < NHC; ++c) a += x[c * D + d0 + d] * q4_sigmoid(g[c][d]);
                        mix[b * D + d0 + d] = a * ih;
                    }
                }
        }
    }
    void combine_batch(const F &o, int B) {
        #pragma omp parallel for schedule(static) num_threads(rt.num_threads)
        for (int b = 0; b < B; ++b) qwen4_hc_combine(&res[b * HC], &o[b * D], &inj[b * NHC], D, NHC);
    }

    void delta(Qwen4LayerRefs &L, int l, int B) {
        constexpr int VH = RT::DN_V_HEADS, QK = RT::DN_QK_HEADS, HD = RT::DN_HDIM;
        const int nt = rt.num_threads;
        multiply({L.attn_qkv_gate, 8}, qa, big.data(), 12288, 12288, B);
        multiply({L.ssm_ba_ram.data(), 8}, qa, ba.data(), 64, 64, B);
        const int dli = rt.dn_idx[l];
        float *c0 = rt.dn_conv_state.data() + std::size_t(dli) * 3 * 8192, *c1 = c0 + 8192, *c2 = c0 + 16384;
        uint16_t *SL = rt.dn_state.data() + std::size_t(dli) * VH * 16384;
        F beta(B * VH), dec(B * VH);
        const bool save = keep && B > 1; float *raw = save ? &cur_inputs[std::size_t(dli) * GMAX * 8192] : nullptr;
        prepare(qb, B, 4096, false);
        #pragma omp parallel num_threads(nt)
        {
            #pragma omp for schedule(static)
            for (int cc = 0; cc < 8192; cc += 64)
                for (int b = 0; b < B; ++b) {
                    float *x = &big[std::size_t(b) * 12288];
                    for (int c = cc; c < cc + 64; ++c) {
                        const float cur = x[c]; if (save) raw[b * 8192 + c] = cur; const float *cw = L.ssm_conv1d.data() + std::size_t(c) * 4;
                        const float a = cw[0] * c0[c] + cw[1] * c1[c] + cw[2] * c2[c] + cw[3] * cur;
                        c0[c] = c1[c]; c1[c] = c2[c]; c2[c] = cur;
                        x[c] = q4_silu(a);
                    }
                }
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                float *Q = &big[std::size_t(b) * 12288], *K = Q + 2048;
                for (int h = 0; h < QK; ++h) {
                    float *qh = Q + h * HD, *kh = K + h * HD; double nq = 0.0, nk = 0.0;
                    for (int d = 0; d < HD; ++d) { nq += qh[d] * qh[d]; nk += kh[d] * kh[d]; }
                    const float iq = (1.0f / 11.3137085f) / static_cast<float>(std::sqrt(nq + static_cast<double>(rt.rms_eps)));
                    const float ik = 1.0f / static_cast<float>(std::sqrt(nk + static_cast<double>(rt.rms_eps)));
                    for (int d = 0; d < HD; ++d) { qh[d] *= iq; kh[d] *= ik; }
                }
                for (int vh = 0; vh < VH; ++vh) {
                    const float a = ba[b * 64 + VH + vh], s = a + L.ssm_dt_bias[vh];
                    beta[b * VH + vh] = q4_sigmoid(ba[b * 64 + vh]);
                    const float sp = (s > 20.0f) ? s : std::log1p(std::exp(s));
                    dec[b * VH + vh] = std::exp(L.ssm_a[vh] * sp);
                }
            }
            // The rows of the state are independent, so the work is split by rows and each row processes the whole batch.
            #pragma omp for schedule(static)
            for (int r0 = 0; r0 < VH * HD; r0 += 16) {
                const int vh = r0 / HD;
                for (int b = 0; b < B; ++b) {
                    const float *x = &big[std::size_t(b) * 12288], *qh = x + (vh % QK) * HD, *kh = x + 2048 + (vh % QK) * HD, *vp = x + 4096;
                    const float be = beta[b * VH + vh]; const __m256 vd = _mm256_set1_ps(dec[b * VH + vh]);
                    for (int r = r0; r < r0 + 16; ++r) {
                        uint16_t *Sr = SL + std::size_t(r) * HD; alignas(32) float sr[HD]; __m256 mk = _mm256_setzero_ps();
                        for (int c = 0; c < HD; c += 8) {
                            const __m256 sv = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(Sr + c))), vd);
                            _mm256_store_ps(sr + c, sv); mk = _mm256_fmadd_ps(sv, _mm256_loadu_ps(kh + c), mk);
                        }
                        const __m256 de = _mm256_set1_ps(be * (vp[r] - hsum256_ps_qk(mk))); __m256 mo = _mm256_setzero_ps();
                        for (int c = 0; c < HD; c += 8) {
                            const __m256 sv = _mm256_fmadd_ps(de, _mm256_loadu_ps(kh + c), _mm256_load_ps(sr + c));
                            _mm_storeu_si128((__m128i *)(Sr + c), _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT));
                            mo = _mm256_fmadd_ps(sv, _mm256_loadu_ps(qh + c), mo);
                        }
                        out[std::size_t(b) * 4096 + r] = hsum256_ps_qk(mo);
                        if (save && b < B - 1) {
                            __m256i *d = reinterpret_cast<__m256i *>(S_after[b].data() + std::size_t(dli) * VH * 16384 + std::size_t(r) * HD);
                            const __m256i *f = reinterpret_cast<const __m256i *>(Sr);
#ifdef DEE_HAS_AVX512
                            for (int i = 0; i < 8; i += 2) _mm512_stream_si512(reinterpret_cast<__m512i *>(d + i), _mm512_loadu_si512(f + i));
#else
                            for (int i = 0; i < 8; ++i) _mm256_stream_si256(d + i, _mm256_loadu_si256(f + i));
#endif
                        }
                    }
                }
            }
            _mm_sfence();
            #pragma omp for schedule(static) collapse(2)
            for (int b = 0; b < B; ++b)
                for (int vh = 0; vh < VH; ++vh) {
                    float *o = &out[std::size_t(b) * 4096 + vh * HD]; const float *zz = &big[std::size_t(b) * 12288 + 8192 + vh * HD];
                    q4_rms_norm_vec(o, L.ssm_norm.data(), o, HD, rt.rms_eps);
                    for (int r = 0; r < HD; ++r) o[r] *= q4_sigmoid(zz[r]);
                }
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) quantize(qb, b, &out[std::size_t(b) * 4096], true, false);
        }
        multiply({L.ssm_out, 8}, qb, blk.data(), D, D, B);
    }

    void qsa(Qwen4LayerRefs &L, int l, int p0, int B) {
        constexpr int QH = RT::GQA_Q_HEADS, KV = RT::GQA_KV_HEADS, HD = RT::GQA_HDIM, ID = RT::QSA_IDX_DIM, IH = RT::QSA_IDX_H, KP = RT::QSA_KPOOL, TK = RT::QSA_TOP_K;
        const int nt = rt.num_threads, g = rt.gqa_idx[l];
        multiply({L.attn_q, 8}, qa, big.data(), 12288, 8192, B);
        multiply({L.attn_k, 8}, qa, k.data(), 512, 512, B);
        multiply({L.attn_v, 8}, qa, v.data(), 512, 512, B);
        int8_t *kc = rt.k_cache[g].data(), *vc = rt.v_cache[g].data(); uint16_t *ks = rt.k_scale[g].data(), *vs = rt.v_scale[g].data();
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int b = 0; b < B; ++b) {
            const int pos = p0 + b; float *x = &big[std::size_t(b) * 12288], *q = &z[std::size_t(b) * 8192];
            for (int h = 0; h < QH; ++h) {
                q4_rms_norm_vec(x + h * 512, L.attn_q_norm.data(), q + h * HD, HD, rt.rms_eps);
                std::memcpy(q + 4096 + h * HD, x + h * 512 + HD, HD * sizeof(float));
            }
            float *kb = &k[b * 512], *vb = &v[b * 512];
            for (int h = 0; h < KV; ++h) q4_rms_norm_vec(kb + h * HD, L.attn_k_norm.data(), kb + h * HD, HD, rt.rms_eps);
            rt.apply_partial_rope_neox(q, QH, HD, pos); rt.apply_partial_rope_neox(kb, KV, HD, pos);
            for (int h = 0; h < KV; ++h) {
                const std::size_t s = std::size_t(pos) * KV + h;
                q4_quantize_kv_head_i8(kb + h * HD, kc + s * HD, &ks[s], HD); q4_quantize_kv_head_i8(vb + h * HD, vc + s * HD, &vs[s], HD);
            }
        }
        std::vector<std::vector<int>> sel(B);
        if (rt.max_seq_len > TK) {   // QSA indexer: projections in parallel, blocks of 4 pooled in order
            F kp(std::size_t(B) * ID), qi(std::size_t(B) * IH * ID);
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int b = 0; b < B; ++b) {
                gemv_ggml_avx2(L.idx_k_proj_ram.data(), L.t_idx_k, &mix[b * D], &kp[b * ID], ID, D, 1);
                if (p0 + b + 1 > TK) gemv_ggml_avx2(L.idx_q_proj_ram.data(), L.t_idx_q, &mix[b * D], &qi[b * IH * ID], IH * ID, D, 1);
            }
            float *kr = rt.idx_k_raw[g].data(); uint16_t *po = rt.idx_k_pool[g].data();
            for (int b = 0; b < B; ++b) {
                const int pos = p0 + b; std::memcpy(kr + std::size_t(pos & 7) * ID, &kp[b * ID], ID * sizeof(float));
                if ((pos + 1) % KP) continue;
                const int bl = pos / KP; alignas(32) float pf[ID]{};
                for (int j = 0; j < KP; ++j) { const float *s = kr + std::size_t((bl * KP + j) & 7) * ID; for (int d = 0; d < ID; ++d) pf[d] += s[d] * (1.0f / KP); }
                q4_rms_norm_vec(pf, L.idx_k_norm.data(), pf, ID, rt.rms_eps); rt.apply_partial_rope_neox(pf, 1, ID, bl * KP);
                q4_f32_to_f16_vec(pf, po + std::size_t(bl) * ID, ID);
            }
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int b = 0; b < B; ++b) if (p0 + b + 1 > TK) {
                float *q = &qi[b * IH * ID];
                for (int h = 0; h < IH; ++h) q4_rms_norm_vec(q + h * ID, L.idx_q_norm.data(), q + h * ID, ID, rt.rms_eps);
                rt.apply_partial_rope_neox(q, IH, ID, p0 + b);
                qwen4_qsa_select_tokens_f16(q, po, p0 + b, KP, TK, IH, ID, sel[b]);   // reads only the blocks that are complete at this position
            }
        }
        prepare(qb, B, 4096, false);
        #pragma omp parallel num_threads(nt)
        {
            F s;
            #pragma omp for schedule(dynamic, 4) collapse(2)
            for (int b = 0; b < B; ++b) for (int h = 0; h < QH; ++h) {
                const bool sp = !sel[b].empty(); const int n = sp ? int(sel[b].size()) : p0 + b + 1, kvh = h / 8;
                const float *qh = &z[std::size_t(b) * 8192 + h * HD], *gh = qh + 4096; float *oh = &out[std::size_t(b) * 4096 + h * HD];
                s.resize(n); float mx = -1e30f;
                for (int i = 0; i < n; ++i) { const std::size_t p = std::size_t(sp ? sel[b][i] : i) * KV + kvh; s[i] = q4_dot_f32_i8(qh, kc + p * HD, ks[p], HD) * (1.0f / 16.0f); if (s[i] > mx) mx = s[i]; }
                float se = 0.0f; for (int i = 0; i < n; ++i) { s[i] = std::exp(s[i] - mx); se += s[i]; }
                const float ie = 1.0f / se; std::memset(oh, 0, HD * sizeof(float));
                for (int i = 0; i < n; ++i) { const std::size_t p = std::size_t(sp ? sel[b][i] : i) * KV + kvh; q4_fmadd_i8_to_f32(s[i] * ie, vc + p * HD, vs[p], oh, HD); }
                for (int d = 0; d < HD; d += 8) _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), q4_sigmoid_avx2(_mm256_loadu_ps(gh + d))));
            }
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) quantize(qb, b, &out[std::size_t(b) * 4096], true, false);
        }
        multiply({L.attn_o, 8}, qb, blk.data(), D, D, B);
    }

    // Small batches: each thread keeps a fixed range of rows of every expert (as in MoeMerged), so the work is balanced even with a few tokens.
    void moe_small(Qwen4LayerRefs &L, int B, const std::vector<int> &e, const F &w) {
        constexpr int NE = RT::N_EXPERTS, TK = RT::TOP_K;
        struct V { MoeExpert x; int n = 0; int t[12], o[12]; };
        std::vector<V> tasks(1); int slot[NE]; std::fill(slot, slot + NE, -1);
        tasks[0].x = {{L.sh_g, L.t_sh_g}, {L.sh_u, L.t_sh_u}, {L.sh_d, L.t_sh_d}};
        for (int b = 0; b < B; ++b) { V &v = tasks[0]; v.t[v.n] = b; v.o[v.n++] = b * NX; }
        for (int b = 0; b < B; ++b) for (int i = 0; i < TK; ++i) {
            const std::size_t x = e[b * TK + i];
            if (slot[x] < 0) { slot[x] = int(tasks.size()); V v; v.x = {{L.exps_g + x * L.exp_g_stride, L.t_exps_g}, {L.exps_u + x * L.exp_u_stride, L.t_exps_u}, {L.exps_d + x * L.exp_d_stride, L.t_exps_d}}; tasks.push_back(v); }
            V &v = tasks[slot[x]]; v.t[v.n] = b; v.o[v.n++] = b * NX + i + 1;
        }
        const int NV = int(tasks.size()), NO = B * NX; std::vector<char> q6(NO);
        for (const V &v : tasks) for (int j = 0; j < v.n; ++j) q6[v.o[j]] = v.x.d.t == 14;
        gn.resize(std::size_t(NO) * H); un.resize(std::size_t(NO) * H);
        #pragma omp parallel num_threads(rt.num_threads)
        {
            const int t = omp_get_thread_num(), n = omp_get_num_threads(), a = H * t / n, b = H * (t + 1) / n, c = D * t / n, d = D * (t + 1) / n;
            for (int i = 0; i < NV; ++i) {
                const V &v = tasks[i];
                for (int j = 0; j < v.n; ++j) rows(v.x.g, qa, v.t[j], &gn[std::size_t(v.o[j]) * H], a, b);
                for (int j = 0; j < v.n; ++j) rows(v.x.u, qa, v.t[j], &un[std::size_t(v.o[j]) * H], a, b);
                for (int j = 0; j < v.n; ++j) { float *g = &gn[std::size_t(v.o[j]) * H]; const float *u = &un[std::size_t(v.o[j]) * H]; for (int r = a; r < b; ++r) g[r] = q4_silu(g[r]) * u[r]; }
            }
            #pragma omp barrier
            #pragma omp for schedule(static)
            for (int o = 0; o < NO; ++o) quantize(qb, o, &gn[std::size_t(o) * H], !q6[o], q6[o]);
            for (int i = 0; i < NV; ++i) for (int m = c; m < d; m += 32) for (int j = 0; j < tasks[i].n; ++j) rows(tasks[i].x.d, qb, tasks[i].o[j], &oex[std::size_t(tasks[i].o[j]) * D], m, std::min(d, m + 32));
            for (int k = 0; k < B; ++k) {
                float *y = &acc[k * D];
                for (int s = 0; s < NX; ++s) {
                    const float ws = w[k * NX + s]; const float *o = &oex[std::size_t(k * NX + s) * D];
                    if (s == 0) for (int r = c; r < d; ++r) y[r] = ws * o[r];
                    else for (int r = c; r < d; ++r) y[r] += ws * o[r];
                }
            }
        }
    }

    void moe(Qwen4LayerRefs &L, int B) {
        constexpr int NE = RT::N_EXPERTS, TK = RT::TOP_K;
        const int nt = rt.num_threads; const bool k256 = L.t_exps_g == 14 || L.t_exps_u == 14 || L.t_sh_g == 14 || L.t_sh_u == 14;
        F rl(std::size_t(B) * NE), w(B * NX); std::vector<int> e(B * TK);
        prepare(qa, B, D, k256); prepare(qb, B * NX, H, true);
        #pragma omp parallel num_threads(nt)
        {
            #pragma omp for schedule(static)
            for (int m0 = 0; m0 < NE; m0 += 4)
                for (int b = 0; b < B; ++b) for (int m = m0; m < m0 + 4; ++m) rl[b * NE + m] = vec_dot_q8_0_avx2(L.router_q8.data() + m * ggml_row_bytes(8, D), &mix[b * D], D);
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                float *r = &rl[b * NE], mx = r[0], sum = 0.0f; std::pair<float, int> t8[NE];
                for (int i = 1; i < NE; ++i) if (r[i] > mx) mx = r[i];
                for (int i = 0; i < NE; ++i) { r[i] = std::exp(r[i] - mx); sum += r[i]; }
                for (int i = 0; i < NE; ++i) t8[i] = {r[i] / sum, i};
                std::partial_sort(t8, t8 + TK, t8 + NE, [](const auto &a, const auto &c) { return a.first > c.first; });
                rt.select_moe_top_p(t8, &e[b * TK], &w[b * NX + 1], false);
                float s = 0.0f; for (int i = 0; i < D; ++i) s += L.shexp_gate_w[i] * mix[b * D + i];
                w[b * NX] = q4_sigmoid(s);
                quantize(qa, b, &mix[b * D], true, k256);
            }
        }
        if (B <= 12) { moe_small(L, B, e, w); return; }
        // Task = one expert with all tokens that selected it. The shared expert is split into groups of tokens to balance the load.
        struct Task { MoeExpert x; std::vector<std::pair<int, int>> t; };   // (token, output slot 0..8)
        std::vector<Task> tasks; std::vector<std::vector<std::pair<int, int>>> by_expert(NE);
        for (int b = 0; b < B; ++b) for (int i = 0; i < TK; ++i) by_expert[e[b * TK + i]].push_back({b, i + 1});
        for (int b0 = 0; b0 < B; b0 += 4) { Task c{{{L.sh_g, L.t_sh_g}, {L.sh_u, L.t_sh_u}, {L.sh_d, L.t_sh_d}}, {}}; for (int b = b0; b < std::min(B, b0 + 4); ++b) c.t.push_back({b, 0}); tasks.push_back(c); }
        for (int i = 0; i < NE; ++i) if (!by_expert[i].empty()) {
            const std::size_t s = i; const MoeExpert x{{L.exps_g + s * L.exp_g_stride, L.t_exps_g}, {L.exps_u + s * L.exp_u_stride, L.t_exps_u}, {L.exps_d + s * L.exp_d_stride, L.t_exps_d}};
            for (std::size_t j = 0; j < by_expert[i].size(); j += 16) tasks.push_back({x, {by_expert[i].begin() + j, by_expert[i].begin() + std::min(by_expert[i].size(), j + 16)}});
        }
        std::stable_sort(tasks.begin(), tasks.end(), [](const Task &a, const Task &b) { return a.t.size() > b.t.size(); });
        #pragma omp parallel num_threads(nt)
        {
            alignas(64) float g[16][H], u[16][H], mid[H];
            #pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < int(tasks.size()); ++i) {
                const Task &c = tasks[i]; const int n = int(c.t.size());
                for (int m = 0; m < H; m += ROW_BLOCK) for (int j = 0; j < n; ++j) rows(c.x.g, qa, c.t[j].first, g[j], m, m + ROW_BLOCK);
                for (int m = 0; m < H; m += ROW_BLOCK) for (int j = 0; j < n; ++j) rows(c.x.u, qa, c.t[j].first, u[j], m, m + ROW_BLOCK);
                for (int j = 0; j < n; ++j) {
                    for (int d = 0; d < H; ++d) mid[d] = q4_silu(g[j][d]) * u[j][d];
                    quantize(qb, c.t[j].first * NX + c.t[j].second, mid, c.x.d.t != 14, c.x.d.t == 14);
                }
                for (int m = 0; m < D; m += 64) for (int j = 0; j < n; ++j) { const int o = c.t[j].first * NX + c.t[j].second; rows(c.x.d, qb, o, &oex[std::size_t(o) * D], m, m + 64); }
            }
            #pragma omp for schedule(static)
            for (int b = 0; b < B; ++b) {
                float *a = &acc[b * D];
                for (int s = 0; s < NX; ++s) {
                    const float ws = w[b * NX + s]; const float *o = &oex[std::size_t(b * NX + s) * D];
                    if (s == 0) for (int d = 0; d < D; ++d) a[d] = ws * o[d];
                    else for (int d = 0; d < D; ++d) a[d] += ws * o[d];
                }
            }
        }
    }

    // Discard the last tokens of the batch and keep the first n (1 <= n <= B). KV and the indexer are overwritten later and need no restoring.
    void rollback(int n) {
        if (n >= B_kept) return;
        const std::size_t N = rt.dn_state.size(), chunk = 1 << 16; uint16_t *d = rt.dn_state.data(); const uint16_t *s = S_after[n - 1].data();
        #pragma omp parallel for schedule(static) num_threads(rt.num_threads)
        for (std::size_t i = 0; i < N; i += chunk) std::memcpy(d + i, s + i, std::min(chunk, N - i) * 2);
        #pragma omp parallel for schedule(static) num_threads(rt.num_threads)
        for (int i = 0; i < 30; ++i) for (int j = 0; j < 3; ++j) {   // the last three inputs of the convolution
            const int t = n - 3 + j; float *c = rt.dn_conv_state.data() + (std::size_t(i) * 3 + j) * 8192;
            std::memcpy(c, t >= 0 ? &cur_inputs[(std::size_t(i) * GMAX + t) * 8192] : &conv_before[(std::size_t(i) * 3 + 3 + t) * 8192], 8192 * sizeof(float));
        }
        if (rt.engram_enabled) std::memcpy(rt.ple_conv_state.data(), ple_after[n - 1].data(), rt.ple_conv_state.size() * sizeof(float));
        rt.token_history.resize(p_kept + n);
        for (float *p : {rt.res_hc.data(), rt.last_trunk_h.data(), rt.batch_h_nextn[0].data()}) std::memcpy(p, &res[std::size_t(n - 1) * HC], HC * sizeof(float));
        B_kept = n;
    }
    // Run a batch that can be rolled back and compute the logits of every token into rt.batch_logits[0..B-1].
    void run_draft(const int32_t *tok, int B, int p0) {
        if (!S_after[0].size()) {
            for (auto &x : S_after) x = AlignedBuffer<uint16_t>(rt.dn_state.size(), false);
            conv_before.resize(rt.dn_conv_state.size()); cur_inputs.resize(std::size_t(30) * GMAX * 8192);
            for (auto &x : ple_after) x.resize(rt.ple_conv_state.size());
        }
        std::memcpy(conv_before.data(), rt.dn_conv_state.data(), rt.dn_conv_state.byte_size());
        keep = true; B_kept = B; p_kept = p0; run(tok, B, p0, false); keep = false;
        const double t = RT::now_ms(); hd.resize(std::size_t(B) * D); const float *px[GMAX]; float *pl[GMAX];
        for (int b = 0; b < B; ++b) {
            qwen4_hc_mix(&res[std::size_t(b) * HC], rt.hc_head_norm.data(), nullptr, 0, rt.hc_head_down_ram.data(), rt.t_hc_hd, rt.hc_head_up_ram.data(), rt.t_hc_hu,
                         nullptr, 0, D, NHC, LR, rt.rms_eps, &hd[b * D], nullptr, rt.num_threads);
            px[b] = &hd[b * D]; pl[b] = rt.batch_logits[b].data();
        }
        rt.run_lm_head_batch(px, B, pl); t_lm += RT::now_ms() - t;
    }

    void run(const int32_t *tok, int B, int p0, bool logits) {
        const std::size_t N = B; const int nt = rt.num_threads;
        res.resize(N * HC); xn.resize(N * HC); mix.resize(N * D); lo.resize(N * (LR + NHC)); inj.resize(N * NHC); big.resize(N * 12288); z.resize(N * 8192); ba.resize(N * 64);
        out.resize(N * 4096); blk.resize(N * D); k.resize(N * 512); v.resize(N * 512); acc.resize(N * D); oex.resize(N * NX * D);
        if (int(rt.token_history.size()) < p0 + B) rt.token_history.resize(p0 + B, tok[0]);
        std::copy(tok, tok + B, rt.token_history.begin() + p0);
        for (int b = 0; b < B; ++b) {
            dequant_row_ggml(rt.tok_embd_ptr + std::size_t(tok[b]) * ggml_row_bytes(rt.tok_embd_type, D), rt.tok_embd_type, &res[b * HC], D);
            for (int c = 1; c < NHC; ++c) std::memcpy(&res[b * HC + c * D], &res[b * HC], D * sizeof(float));
        }
        for (int l = 0; l < RT::N_LAYERS; ++l) {
            auto &L = rt.layers[l]; double t = RT::now_ms(); auto lap = [&](double &a) { const double n = RT::now_ms(); a += n - t; t = n; };
            if (L.is_ple && rt.engram_enabled) {
                const int nh = int(rt.ple_cfg.n_heads); ple.resize(8 * D);
                for (int b0 = 0; b0 < B; b0 += 8) {
                    const int nb = std::min(8, B - b0); int32_t r[8 * 32]{};
                    for (int j = 0; j < nb; ++j) qwen4_ple_hash_rows(rt.ple_cfg, rt.token_history.data(), p0 + b0 + j, r + j * nh);
                    rt.engram_io.submit_async_batch(r, nb); rt.engram_io.wait_and_dequant_batch(ple.data(), nb);
                    for (int j = 0; j < nb; ++j)
                        qwen4_ple_forward_token(&ple[j * D], &res[(b0 + j) * HC], L.ple_key_ram.data(), L.t_ple_key, L.ple_value_ram.data(), L.t_ple_value,
                            L.ple_norm_key.data(), L.ple_norm_query.data(), L.ple_norm_conv.data(), L.ple_conv1d.data(), rt.ple_conv_state.data(),
                            D, NHC, int(rt.ple_cfg.conv_kernel), int(rt.ple_cfg.ngram_size), rt.rms_eps, nt),
                        (keep && b0 + j < B - 1 ? void(std::copy(rt.ple_conv_state.data(), rt.ple_conv_state.data() + rt.ple_conv_state.size(), ple_after[b0 + j].data())) : void());
                }
                lap(t_ple);
            }
            mix_batch(L.hc_attn_norm.data(), L.hc_attn_down_inj, L.hc_attn_up, B); lap(t_hc);
            prepare(qa, B, D, false);
            #pragma omp parallel for schedule(static) num_threads(nt)
            for (int b = 0; b < B; ++b) quantize(qa, b, &mix[b * D], true, false);
            if (L.is_full_attn) qsa(L, l, p0, B); else delta(L, l, B);
            lap(t_dense);
            combine_batch(blk, B); mix_batch(L.hc_ffn_norm.data(), L.hc_ffn_down_inj, L.hc_ffn_up, B); lap(t_hc);
            moe(L, B); lap(t_moe);
            combine_batch(acc, B); lap(t_hc);
        }
        const float *r = &res[std::size_t(B - 1) * HC];
        for (float *p : {rt.res_hc.data(), rt.last_trunk_h.data(), rt.batch_h_nextn[0].data()}) std::memcpy(p, r, HC * sizeof(float));
        rt.has_last_trunk_h = true;
        if (logits) {   // same as the end of forward_token
            qwen4_hc_mix(rt.res_hc.data(), rt.hc_head_norm.data(), nullptr, 0, rt.hc_head_down_ram.data(), rt.t_hc_hd, rt.hc_head_up_ram.data(), rt.t_hc_hu,
                         nullptr, 0, D, NHC, LR, rt.rms_eps, rt.mixed_x.data(), nullptr, nt);
            if (rt.use_1bit_lm_head && rt.lm_1bit_sieve.loaded) {
                if (rt.output_type == 8) rt.lm_1bit_sieve.forward_q8_0_1bit_sieve(rt.output_ram.data(), rt.mixed_x.data(), rt.logits.data(), nt, rt.sieve_k_cand);
                else rt.lm_1bit_sieve.forward_q6k_1bit_sieve(rt.output_ram.data(), rt.mixed_x.data(), rt.logits.data(), nt, rt.sieve_k_cand);
            } else gemv_ggml_avx2(rt.output_ram.data(), rt.output_type, rt.mixed_x.data(), rt.logits.data(), rt.vocab_size, D, nt);
        }
    }
    // DEE_BATCH = batch size (default 64; 0 or 1 = token by token).
    static int batch_size() { static const int b = [] { const char *e = std::getenv("DEE_BATCH"); return std::clamp(e ? std::atoi(e) : 64, 0, BMAX); }(); return b; }
};
} // namespace n100
