// Copyright 2026 Đặng Minh Tuấn
// SPDX-License-Identifier: Apache-2.0
// New file, not part of the original dynamic-engram-engine, whose functions it uses; see CHANGES.md.
#pragma once
// Copy the weights from the mapped file to anonymous memory. DEE_PAGES: 0 = keep the file mapping (4 KB pages in the page cache),
// 1 = copy, 4 KB pages, 2 = copy, 2 MB pages. A page is placed on the socket of the thread that copies it.
#include <omp.h>
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "qwen25_gguf_tokenizer.hpp"
namespace n100 {
inline void copy_weights(GgufModelFile &g, int nt) {
    const char *e = std::getenv("DEE_PAGES"); const int k = e ? std::atoi(e) : 0;
    if (k <= 0 || !g.mapped) return;
    constexpr std::size_t H = std::size_t(2) << 20;
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t n = g.file_size, len = (n + H - 1) / H * H;
    char *p = static_cast<char *>(mmap(nullptr, len + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (p == MAP_FAILED) { std::fprintf(stderr, "[PAGES] memory allocation failed, keeping the file mapping\n"); return; }
    char *a = reinterpret_cast<char *>((reinterpret_cast<std::uintptr_t>(p) + H - 1) / H * H);
    if (a > p) munmap(p, a - p);
    if (p + H > a) munmap(a + len, p + H - a);
    const int r = madvise(a, len, k == 2 ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (std::size_t i = 0; i < n; i += H) std::memcpy(a + i, g.mapped + i, std::min(H, n - i));
    munmap(const_cast<uint8_t *>(g.mapped), n);
    g.mapped = reinterpret_cast<const uint8_t *>(a);
    mprotect(a, len, PROT_READ);
    long kb = 0; if (FILE *f = std::fopen("/proc/self/smaps_rollup", "r")) { char s[256]; while (std::fgets(s, sizeof s, f)) std::sscanf(s, "AnonHugePages: %ld", &kb); std::fclose(f); }
    std::fprintf(stderr, "[PAGES %d] copied %.1f GB in %.1f s, 2 MB pages: %.1f GB, madvise %d\n", k, n / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), kb * 1024 / 1e9, r);
}
} // namespace n100
