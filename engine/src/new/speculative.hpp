// Copyright 2026 Đặng Minh Tuấn
// SPDX-License-Identifier: Apache-2.0
// New file, not part of the original dynamic-engram-engine, whose functions it uses; see CHANGES.md.
#pragma once
// Speculative decoding for NATIVE_GGUF with an adaptive draft length.
// Every emitted token is chosen by the full model, so the text is identical to token-by-token generation.
#include <cstdlib>
#include <string>
#include "batched_prompt.hpp"

namespace n100 {
// Per draft source: probability that draft token j is accepted (given that the previous ones were accepted)
// and time per step; the draft length with the most tokens per millisecond is selected.
struct DraftTuner {
    static constexpr int KM = 7;
    double p[KM], n_p[KM]{}, ms[KM + 1]{}; long n_step[KM + 1]{}, n_tried[KM]{}, n_accepted[KM]{}; int kmax, since_probe = 0, k_prev = 0;
    DraftTuner(double p0, int km) : kmax(km) { for (double &x : p) x = p0; }
    double cost(int k, double t1) const {   // estimated time (ms) of a step with k draft tokens
        if (n_step[k] >= 2) return ms[k];
        int a = -1, b = -1; for (int i = 0; i < k; ++i) if (n_step[i] >= 2) a = i; for (int i = kmax; i > k; --i) if (n_step[i] >= 2) b = i;
        const double ta = a >= 0 ? ms[a] : t1; const int ka = a >= 0 ? a : 0;
        if (b >= 0) return ta + (ms[b] - ta) * (k - ka) / (b - ka);
        return ta + 0.4 * t1 * (k - ka);   // not measured yet: assume that each draft token adds 40% of an ordinary step
    }
    double rate(int k, double t1) const { double e = 1, q = 1; for (int j = 0; j < k; ++j) { q *= p[j]; e += q; } return e / cost(k, t1); }
    int choose(double t1) {
        if (n_step[0] < 2) return 0;                 // measure the cost of an ordinary step first
        if (n_step[1] < 3 && warmup++ < 6) return 1;   // then a few steps with one draft token
        int best = 0; double m = rate(0, t1);
        for (int k = 1; k <= kmax; ++k) if (rate(k, t1) > m) { m = rate(k, t1); best = k; }
        if (best != k_prev && rate(best, t1) < 1.03 * rate(k_prev, t1)) best = k_prev;   // change only if the gain is clear
        k_prev = best;
        // Every 24 steps, try a neighbouring length for 3 consecutive steps, alternating up and down.
        if (probes_left > 0) { --probes_left; return std::clamp(best + direction, 0, kmax); }
        if (++since_probe >= 24) { since_probe = 0; direction = (best == 0 || direction < 0) ? 1 : -1; probes_left = 2; return std::clamp(best + direction, 0, kmax); }
        return best;
    }
    int warmup = 0, probes_left = 0, direction = -1;
    void record(int k, int accepted, double t, bool timed) {   // timed = false: the step included MTP catch-up work, so its cost is not representative
        if (timed) ms[k] = n_step[k] ? ms[k] + (t - ms[k]) * std::max(0.1, 1.0 / (n_step[k] + 1)) : t;
        if (timed) ++n_step[k];
        for (int j = 0; j < k && j <= accepted; ++j) {
            const double ok = j < accepted; ++n_tried[j]; n_accepted[j] += j < accepted;
            n_p[j] = std::min(n_p[j] + 1, 30.0); p[j] += (ok - p[j]) / (n_p[j] + 2);
        }
    }
};

struct Speculative {
    using RT = Qwen4MoeRuntime;
    RT &rt; BatchedPrompt &batch;
    bool has_mtp, has_lookup; int k_fixed;   // k_fixed < 0: adaptive
    DraftTuner d[3]{{0.6, 3}, {0.5, 7}, {0.8, 7}};   // 0: MTP, 1: lookup match of 3-5 tokens, 2: lookup match of 6 or more tokens
    double t1 = 0; long n1 = 0;
    std::vector<std::vector<float>> h_pending; std::vector<int32_t> tok_pending; int p_pending = 0;   // (h, next token) pairs not yet processed by MTP

    static const char *mode() { return std::getenv("DEE_DRAFT"); }
    static bool enabled() { const char *e = mode(); return e && std::string(e) != "0"; }
    static bool source_enabled(const char *name) { const char *e = std::getenv("DEE_DRAFT_SOURCE"); const std::string s = e ? e : "all"; return s == "all" || s == name; }
    Speculative(RT &r, BatchedPrompt &l) : rt(r), batch(l), has_mtp(r.mtp.loaded && source_enabled("mtp")), has_lookup(source_enabled("lookup")) {
        const std::string e = mode(); k_fixed = e == "auto" ? -1 : std::clamp(std::atoi(e.c_str()), 1, 7);
        rt.ensure_batch_verify_buffers(1);
    }
    void queue_mtp(const float *h, int p, int32_t next_tok) {
        if (!has_mtp) return;
        if (!h_pending.empty() && p_pending + int(h_pending.size()) != p) { h_pending.clear(); tok_pending.clear(); }
        if (h_pending.empty()) p_pending = p;
        if (h_pending.size() >= 256) { h_pending.erase(h_pending.begin(), h_pending.begin() + 128); tok_pending.erase(tok_pending.begin(), tok_pending.begin() + 128); p_pending += 128; rt.mtp.kv_valid_start = p_pending; }
        h_pending.emplace_back(h, h + RT::HC_DIM); tok_pending.push_back(next_tok);
    }
    // After the prompt: prime MTP with the tokens of the last batch.
    void prime(const std::vector<int32_t> &tok, int p_last, int B) {   // tok[..] is the whole history; the last batch starts at p_last
        h_pending.clear(); tok_pending.clear(); if (!has_mtp) return;
        rt.mtp.kv_valid_start = p_last;
        for (int b = 0; b + 1 < B; ++b) queue_mtp(&batch.res[std::size_t(b) * RT::HC_DIM], p_last + b, tok[p_last + b + 1]);
    }
    // Find the best earlier occurrence of the end of the text; return the match length and copy the k tokens that follow it.
    int lookup(int32_t next_tok, int pos, int k, int32_t *out, int &n_out) const {
        n_out = 0; if (!has_lookup || pos < 8) return 0;
        const auto &h = rt.token_history; int best = 0, found_at = -1;
        for (int i = pos - 1; i >= 2; --i) {   // h[i] corresponds to the next token
            if (h[i] != next_tok) continue;
            int m = 1; while (m < 12 && i - m >= 0 && h[i - m] == h[pos - m]) ++m;
            if (m > best) { best = m; found_at = i; if (m == 12) break; }
        }
        if (best < 3) return 0;
        for (int j = 1; j <= k && found_at + j < pos; ++j) out[n_out++] = h[found_at + j];
        return n_out ? best : 0;
    }
    // Generation loop. emit(tok): emit; pick(logits): choose a token with the original sampler; is_end(tok): end-of-text token.
    template <class Emit, class Pick, class IsEnd, class OnStep>
    void generate(int32_t &next_tok, int &pos, int &gen, int max_gen, int max_seq, const volatile int &stop, Emit emit, Pick pick, IsEnd is_end, OnStep on_step) {
        while (gen < max_gen && pos < max_seq - 1 && !stop) {
            if (is_end(next_tok)) break;
            emit(next_tok); ++gen; if (gen >= max_gen || pos >= max_seq - 1) break;
            const double t0 = RT::now_ms(); int32_t v[8]; v[0] = next_tok;
            const int room = std::min({7, max_seq - 2 - pos, max_gen - gen}); int32_t draft[7]; int n_draft = 0, k = 0;
            const int m = lookup(next_tok, pos, std::max(0, room), draft, n_draft);
            const int source = m >= 6 ? 2 : m >= 3 ? 1 : 0;
            queue_mtp(rt.last_trunk_h.data(), pos - 1, next_tok); bool catch_up = false;
            if (source || has_mtp) k = std::min(room, k_fixed >= 0 ? std::min(k_fixed, d[source].kmax) : d[source].choose(t1 > 0 ? t1 : 35));
            if (source) k = std::min(k, n_draft);
            if (k < 0) k = 0;
            if (k && source) std::copy(draft, draft + k, v + 1);
            else if (k) {
                catch_up = h_pending.size() > 6;
                if (catch_up && h_pending.size() > 80) { const std::size_t n_drop = h_pending.size() - 80; h_pending.erase(h_pending.begin(), h_pending.begin() + n_drop); tok_pending.erase(tok_pending.begin(), tok_pending.begin() + n_drop); p_pending += int(n_drop); rt.mtp.kv_valid_start = p_pending; }
                std::vector<const float *> hs; for (auto &x : h_pending) hs.push_back(x.data());
                v[1] = rt.mtp_catchup_and_draft_n(hs.data(), tok_pending.data(), int(hs.size()), p_pending, rt.batch_logits[RT::MAX_VB].data());
                h_pending.clear(); tok_pending.clear();
                for (int j = 2; j <= k; ++j) { const std::vector<float> h(rt.mtp.last_h_out.data(), rt.mtp.last_h_out.data() + RT::HC_DIM); const float *ph = h.data(); v[j] = rt.mtp_catchup_and_draft_n(&ph, &v[j - 1], 1, pos + j - 2, rt.batch_logits[RT::MAX_VB].data()); }
            }
            const double t_draft = RT::now_ms() - t0; int j = 0; bool finished = false;
            if (k == 0) {
                rt.forward_token(next_tok, pos, true); next_tok = pick(rt.logits.data()); ++pos;
            } else {
                batch.run_draft(v, k + 1, pos);
                for (;;) {
                    const int32_t t = pick(rt.batch_logits[j].data());
                    if (j < k && t == v[j + 1] && !is_end(t)) {
                        emit(t); ++gen; ++j; next_tok = t;
                        if (gen >= max_gen || pos + j >= max_seq - 1) { finished = true; break; }
                    } else { next_tok = t; break; }
                }
                const int n_keep = finished ? j : j + 1;
                for (int b = 0; b + 1 < n_keep; ++b) queue_mtp(&batch.res[std::size_t(b) * RT::HC_DIM], pos + b, v[b + 1]);
                batch.rollback(n_keep); pos += n_keep;
            }
            const double dt = RT::now_ms() - t0;
            if (k == 0) { ++n1; t1 = n1 == 1 ? dt : t1 + (dt - t1) * 0.1; }
            for (int i = 0; i < 3; ++i) if (k == 0 ? true : i == source) { if (k == 0 && i != source) { d[i].ms[0] = t1; d[i].n_step[0] = n1; } else d[i].record(k, j, dt, !catch_up); }
            t_draft_total += t_draft; ++n_steps; on_step(dt, finished ? j : j + 1);
            if (finished) break;
        }
    }
    double t_draft_total = 0; long n_steps = 0;
    void report() const {
        const char *name[3] = {"MTP", "lookup 3-5", "lookup 6+"};
        std::fprintf(stderr, "[SPECULATIVE] %ld steps, draft %.1f ms/step, one token %.1f ms\n", n_steps, t_draft_total / std::max(1L, n_steps), t1);
        for (int i = 0; i < 3; ++i) {
            std::fprintf(stderr, "  %-10s", name[i]);
            for (int k = 0; k <= d[i].kmax; ++k) if (d[i].n_step[k] && (k || !i)) std::fprintf(stderr, " | k=%d: %ld steps %.1f ms", k, d[i].n_step[k], d[i].ms[k]);
            for (int j = 0; j < d[i].kmax; ++j) if (d[i].n_tried[j]) std::fprintf(stderr, " | accepted %d: %ld/%ld", j + 1, d[i].n_accepted[j], d[i].n_tried[j]);
            std::fprintf(stderr, "\n");
        }
    }
};
} // namespace n100
