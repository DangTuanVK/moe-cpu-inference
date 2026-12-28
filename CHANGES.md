# Changes to dynamic-engram-engine

Original: https://github.com/marcin-titkin/dynamic-engram-engine, commit `3fc6f56`, Apache 2.0.

**New files** in `engine/src/new/`:
- `moe_merged.hpp`: the nine experts of a layer in one parallel region
- `batched_prompt.hpp`: batched prompt processing
- `speculative.hpp`: speculative decoding with an adaptive draft length
- `q8_avx512.hpp`: AVX-512 kernels for Q8_0
- `large_pages.hpp`: copying the weights to memory with 4 KB or 2 MB pages

On CPUs without AVX-512 the new files use the 256-bit row kernels of the original engine. Compiling with `-DDEE_NO_AVX512` selects the same code on a CPU that has AVX-512; the generated text is the same.

**Modified files.** Each changed block is enclosed by `[MODIFIED] begin` and `[MODIFIED] end`; a replaced line is kept as a comment that starts with `original:`.
- `engine/src/qwen4_moe_runtime.hpp`: accepts Vietnamese letters in the output vocabulary filter (see below), calls the merged MoE block, and records router decisions when `DEE_TRACE` is set
- `engine/src/kernel_gguf_qk.hpp`: calls the AVX-512 kernel when it is enabled
- `engine/tools/dynamic_engram_cli.cpp`: connects batched prompt processing, speculative decoding and large pages to the command-line program
- `engine/CMakeLists.txt`: the value of `-march` can be set with `DEE_MARCH`

The other 48 files in `engine/` are identical to the original. The first commit of this repository contains the original files without any change, so the second commit shows every line added or modified for the paper:

```
git diff $(git rev-list --max-parents=0 HEAD) HEAD -- engine
```

 The documentation, user interface and tests of the original project are not included.

## Patch for Vietnamese letters

The output vocabulary filter of the original engine rejects tokens that contain ơ, ư or letters in the range U+1E80 to U+1EFF. `vietnamese-letters.patch` allows these letters. The baseline in the paper (`dee_baseline`) is commit `3fc6f56` with this patch and no other change. `build.sh` applies the patch.
