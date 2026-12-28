# MoE inference on server CPUs

Source code and measurement data for the paper *Accelerating Mixture-of-Experts Language Model Inference on Server CPUs: A Memory-Bandwidth Approach*.

The experiments use Qwen4-35B-A3B (GGUF, `UD-Q4_K_M`) on one socket of an Intel Xeon Gold 6336Y.

## Origin of the engine

The engine in `engine/` is based on [dynamic-engram-engine](https://github.com/marcin-titkin/dynamic-engram-engine) by marcin-titkin (commit `3fc6f56`, Apache 2.0). Changes are described in [CHANGES.md](CHANGES.md). The baseline in the paper is this commit with one small patch that allows Vietnamese letters in the output.

| Files in `engine/` | Status |
|---|---|
| `src/new/` (5 files) | **New**, written for the paper |
| `src/qwen4_moe_runtime.hpp`, `src/kernel_gguf_qk.hpp`, `tools/dynamic_engram_cli.cpp`, `CMakeLists.txt` | **Modified**; changed blocks are marked `[MODIFIED]` |
| All other files (48) | **Original**, identical to commit `3fc6f56` |

The first commit of this repository contains only the original files. The second commit shows every line added or modified for the paper.

## Techniques

| Section | File | Setting |
|---|---|---|
| 4.1 Experts in one parallel region | `engine/src/new/moe_merged.hpp` | `DEE_MOE_MERGED=0` disables it |
| 4.2 Batched prompt processing | `engine/src/new/batched_prompt.hpp` | `DEE_BATCH=0/16/64/128` (default 64) |
| 4.3 Adaptive speculative decoding | `engine/src/new/speculative.hpp` | `DEE_DRAFT=0/1/3/auto`; `auto` is adaptive (default off) |
| 5.5 AVX-512 kernels | `engine/src/new/q8_avx512.hpp` | `DEE_Q8=0/1/4` |
| 5.5 2 MB pages | `engine/src/new/large_pages.hpp` | `DEE_PAGES=0/1/2` |

## Directories

| Directory | Contents |
|---|---|
| `engine/` | Modified engine |
| `bandwidth-analysis/` | Memory bandwidth, bytes read per token, time per block, comparison with `llama.cpp` (Table 1) |
| `component-tests/` | Separate tests of the MoE block, kernels, batching, speculative decoding and large pages (Table 5) |
| `router-traces/` | Router traces: 8 expert indices × 40 layers per token (`*.bin`, uint8) |
| `main-results/` | Repeated measurements for Tables 2 and 3, and distinct experts per batch size (Figure 1) |

The log for Tables 2 and 3 is `main-results/results-tables-2-3.txt`; Table 4 (total time) is calculated from the same log, as prompt time plus 200 tokens divided by the generation speed. The generated text and engine messages of each run are in `main-results/results-tables-2-3/`. In the log, `doc` is the prompt test (Table 2), `sinh` the generation test (Table 3), `goc` the baseline, `gop` the merged version, `lo16`, `lo64` and `lo128` the batch sizes, and `nong` the warm-up run.

The result files (`*.txt`) are the unmodified output of earlier versions of the scripts and contain Vietnamese labels: `luồng` means threads, `lần` run, `đọc` prompt processing, `sinh` generation, `gốc` baseline, `gộp` merged, `lượt` step, `nháp` draft, `nhận` accepted, `giống` identical, `bỏ` rejected run, `DOC LO` batched prompt processing, `SUY DOAN` speculative decoding, `TRANG` or `trang` pages, `doan` draft length (`tu` is adaptive), `XONG` done, `anh`/`ma`/`viet` English/source code/Vietnamese text, and `khác` the average number of cores used by other processes during the run.

The six texts used to record the router traces (English, source code and Vietnamese, two each) are not included. The traces are sufficient to reproduce Figure 1.

Three test prompts in `component-tests/` contain text from the original engine (Apache 2.0): `prompt_short.txt` and `prompt_long.txt` are excerpts from its `POSTMORTEM.md`, and `spec_source.txt` contains a function from `kernel_gguf_qk.hpp`.

## Reproducing the results

Requirements: Linux, a CPU with AVX-512 VNNI (tested on Ice Lake-SP), GCC 10 or later, and about 46 GB of disk space for the model. CPUs with AVX-VNNI but without AVX-512, such as Intel Core Ultra, are also supported with GCC 11 or later; see [laptop/README.md](laptop/README.md).

1. Download the `UD-Q4_K_M` file of Qwen4-35B-A3B and the Q8_0 Engram file (Unsloth versions on Hugging Face), and place them as follows:
   ```
   models/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
   models/Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
   ```
2. Run `./build.sh`. It downloads the original engine at the commit above, applies the patch, and builds the baseline (`dee_baseline`) and the modified engine.
3. Run `main-results/run_tables_2_3.sh` to measure Tables 2 and 3. The script assumes two sockets with 48 physical cores in total and even-numbered CPUs on socket 0. On other machines, change `OMP_PLACES` and `taskset`.
4. Run `cd main-results && python3 distinct_experts.py` to reproduce Figure 1. This step needs `numpy` but not the model.

The scripts in `component-tests/` were written during development, when each step had its own executable (`dee`, `dee_q8`, `dee_batched`, `dee_speculative`, `dee_pages`). `build.sh` creates these names as links to a single build of the final code.

## Limitations

Only one model and one CPU type were tested, with contexts shorter than 2,048 tokens. The engine supports only Qwen4-35B-A3B.

## Licence

Apache 2.0. See [LICENSE](LICENSE). The original engine is copyright 2026 Marcin Titkin. The new files listed in [CHANGES.md](CHANGES.md) are copyright 2026 Đặng Minh Tuấn.
