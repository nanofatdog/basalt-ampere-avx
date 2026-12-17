# Basalt-Ampere v0.7.2 (sm_86) + AVX-only CPU port

Engine upgrade for the Xeon E5-2690 v2 (AVX only, no AVX2/FMA/F16C) + 2x RTX 3060 host.
Kept beside the original 0.6.2 sm_86 fork (`/root/basalt-3060-12gb`) for rollback.

## Base
- Source: https://github.com/dunkman/Basalt-Ampere branch `ampere-sm86`
  (`v0.7.2-ampere.1`, base commit `a9e0d93`).
- This fork is the standalone NVIDIA Ampere (sm_86) port of Basalt-Ada v0.7.2 (upstream v0.7.2),
  with native sm_86 FP16-MMA / E4M3 fallbacks so an RTX 30-series card can be the main GPU.
- Upstream 0.7.3/0.8.0 main kernels require Blackwell (sm_120); the 0.8.0 upstream README still says
  main = Blackwell and sm_86/sm_80 only as peer tiers. So 0.7.2-ampere is the newest stock sm_86
  main-GPU engine available at the time of this port (2026-12-17).

## AVX-only CPU port
- Patch source: `labastov/basalt-avx` v0.7.3, commit `2769b56ff`
  ("basalt-avx: CPU-движок без AVX2 — AVX-флор для basalt v0.7.3").
- Applied to this tree (commit `cfb267b47` on branch `avx-sm86`), essential files only:
  - `CMakeLists.txt`: `-mavx`/no-AVX2 floor flags, generic dots build, q8k_avx1 source/tests.
  - `include/basalt/ggml/ggml.h`: generic + generic_avx dot tables.
  - `src/kernels/cpu/ggml/ggml_cpu_dots_generic.c` (new): scalar ggml dots.
  - `src/kernels/cpu/ggml/ggml_cpu_dispatch.cpp`: AVX-512 -> AVX2 -> generic_avx -> generic.
  - `include/basalt/kernels/cpu/q8k_avx1.hpp`, `src/kernels/cpu/q8k_avx1.cpp` (new):
    128-bit-lane Q8_K activation quantizer for the AVX floor.
  - `src/kernels/cpu/kq_avx1.cpp`: build guard (AVX, no AVX2/FMA/F16C).
  - `src/kernels/cpu/native_expert.cpp`: quantize_act AVX1 ladder.
  - `src/kernels/cpu/x86_absent.cpp`: AVX1 stub.
  - `src/models/qwen4exp/decode/verify/cpu_warm.cpp`: runtime AVX2/scalar dispatch for
    `warm_logits` (the AVX2 kernel would SIGILL on this CPU).
  - `src/models/qwen4exp/load/qfn_run.cpp`: startup gate changed to AVX floor (this file is
    `engine_run.cpp` in upstream v0.7.3; 0.7.2 has it as `qfn_run.cpp`).
- Extras from the v0.7.3 patch (SMT/`--pool-affinity smt`, worker pinning, router any-name fallback)
  were NOT ported. `BASALT_POOL_NOPIN` pinning is absent, so CPU pool placement stays OS-chosen.
- `serve/router.py`/`handler.py` changes from the patch are not applied.

## Build
```sh
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF
cmake --build build -j"$(nproc)"
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Produced `bin/basalt`, `bin/basalt-bench`, `bin/basalt-probe`, `bin/basalt-vision`.

## Tested (2026-12-17, IQ3_XXS pack, ctx 524288, max-running 2, peer)
- AVX-only gate passes; `generate` single GPU exit 0 (18.75 tok/s, CPU/RAM experts).
- Server 2 GPU peer: ready, `kv 0.7/7.1GiB ... ceiling=560640` (MTP) / `ceiling=639488` (DFlash2)
  -> one full 512K conversation fits; two large ones still do not.
- Prose (same 4-line prompt): MTP 86.8 tok/s / draft 13/27 (48 %);
  DFlash2 85.8 tok/s / draft 56 %.
- Code prompt: DFlash2 101.2 tok/s (draft 72/95 = 76 %); MTP 95.7 tok/s (50/73 = 68 %).
  -> DFlash2 is the run.sh default.
- Vision: one image OK (98.9 tok/s); 33 images in one request OK (prompt 2214 tokens, no
  32-picture error; new engine uses `kRunningMaxImages` = 4096).
- Loop safeguards in run.sh: `--thinking-loop-tokens 64 --reasoning-budget-tokens 8192
  --repetition-penalty 1.05 --penalty-last-n 1024`.
- Warnings seen (same harmless class as before): `prefill gemm: no one algorithm for a
  2048 x 2048 product...`, `the device-planned MoE tail is off: an expert format the kernels
  do not cover`.

## Limits
- Qwen4 STQ packs (`hc_fp8`/`dense_i8`/`head_i8`, `experts.layout` v8) are NOT loadable on this
  sm_86 build: `hc_fp8` packs need Ada/Blackwell (sm_89+); upstream Qwen4 STQ is single-GPU only.
- No AVX2/FMA: only the AVX floor kernels run; CPU experts are slow by nature.
- Original 0.6.2 fork and its AVX/MTP/4096-image fixes remain at `/root/basalt-3060-12gb`
  (run with `bash run-old.sh`); pre-update snapshot: `/root/basalt-engine-pre-update-20261217/`.
