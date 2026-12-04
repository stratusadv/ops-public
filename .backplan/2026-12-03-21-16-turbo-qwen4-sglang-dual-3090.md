# turbo-qwen4-sglang-dual-3090

- Developer: Nathan Johnson (nathanj@stratusadv.com)
- Status: Executed
- Date: 2026-12-03-21-16

Headless run: session rules forbid approval questions, so the goal is derived
from the request and flagged as assumed; execution proceeds without sign-off.
Assumed goal: a house-style turbo SGLang docker setup script for 2 x RTX 3090
serving Qwen4-35B-A3B in instruct (non-thinking) mode as `stratus.turbo`, with
a 4-bit checkpoint if one exists that runs on Ampere.

## End State

`debian/docker/turbo/qwen-4-35b-a3b-nvidia-sglang-docker-setup.sh` exists,
follows the house docker-setup pattern (stop-and-remove, pull, `docker run`
named `vllm` with autoheal + health probe, restart-timer install), serves
`stratus.turbo` from a 4-bit Qwen4-35B-A3B checkpoint on 2 x RTX 3090 in
instruct mode, and passes `bash -n`.

## Observable Concern

SM86 (3090) is not an upstream-verified platform for Qwen4: the recipe hangs
on the NVFP4 Marlin W4A16 fallback (SM80+ gate verified in SGLang source),
triton QSA/GDN kernels, and a bfloat16 QSA indexer (the fp8 indexer is
SM90/SM100/SM12x only); if any of those kernels turns out SM90+ only, the
first boot on the host fails and there is no released 4-bit fallback yet.

## Current State

- Qwen/Qwen4-35B-A3B (released 2026-12-03): `Qwen4MoeForConditionalGeneration`,
  hybrid GDN (30 linear layers) + QSA sparse attention (10 full layers),
  256 experts top-8, 1M native context, vision encoder, in-checkpoint MTP
  (1 layer, 2B), 20B n-gram PLE table at layer 2. Thinking is controlled by
  `enable_thinking` / `reasoning_effort` (`off` = instruct).
- Checkpoints (HF API search verified): BF16 (106 GiB incl. PLE),
  Qwen/Qwen4-35B-A3B-FP8 (56 GiB), RadixArk/Qwen4-35B-A3B-NVFP4 (44 GiB).
  No AWQ/GPTQ/INT4 repack exists yet (searches for AWQ, GPTQ, Int4, and
  cyankiwi's Qwen4 repos all empty). GGUF/MLX variants are not SGLang-loadable.
- RadixArk NVFP4 config verified: ModelOpt `MIXED_PRECISION` (NVFP4 routed
  experts group_size 16, FP8 PLE ngram table, everything else BF16 incl.
  `mtp*`, `lm_head`, embeddings, shared experts, vision). So `--quantization`
  must stay unset (auto-resolves to modelopt_mixed; the Flash-Next cookbook
  warns against passing it for MIXED_PRECISION exports).
- SGLang source verified (main): `ModelOptFp4Config.get_min_capability() = 80`;
  NVFP4 MoE marlin fallback `(8,0) <= capability < (10,0)`; dense NVFP4 marlin
  documented for SM80-SM90; `--qsa-indexer-dtype` choices auto/bfloat16/fp8_e4m3
  with fp8 gated to SM90/SM100; `--preferred-sampling-params` exists (JSON
  launch-time sampling defaults).
- Qwen4 support is not in an SGLang release; day-0 image `lmsysorg/sglang:qwen4`
  (Docker Hub tag verified active, pushed 2026-12-04). Cookbook:
  docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.
- Cookbook RTX 5090 recipe (closest verified shape): NVFP4 + PLE host-RAM
  offload (`--ple-offload-embedding`, ~25 GiB pinned host), marlin auto-selected
  on SM12x, triton attention auto-selected off Blackwell, NEXTN 3/1/4 MTP,
  `--cuda-graph-backend-prefill disabled`. Pinned-host PLE needs
  `--ulimit memlock=-1` (RTX PRO 6000 notes). DFlash2 needs a build newer than
  the published qwen4 image, so MTP is the speculative path.
- Qwen non-thinking sampling preset: temp 0.7, top_p 0.8, top_k 20, min_p 0,
  presence_penalty 1.5, repetition_penalty 1.0 (checkpoint generation_config
  ships the thinking preset, so instruct defaults must be set server-side).
- House patterns: `thinking/qwen-3-8-next-nvidia-sglang-docker-setup.sh`
  (sglang structure, /etc/environment sourcing, extra_buffer radix, page 64,
  mamba bf16, cache report, drop-cache-after-load, disable-custom-all-reduce)
  and `turbo/qwen-3-8-27b-nvidia-vllm-docker-setup.sh` (3090 reference:
  instruct mode, 64K context, non-thinking sampling, header hardware notes).
- VRAM math: ~27 GiB GPU-resident weights (44 minus ~19 GiB PLE) / TP2 =
  ~13.5 GiB/GPU; mem-fraction 0.85 leaves ~7 GiB/GPU for pools; 128 bf16
  mamba slots ~1.9 GiB/GPU; KV ~20 KiB/token total (10 layers, 2 KV heads,
  head_dim 256, bf16) + bf16 QSA indexer 640 B/token.
- No GPU/docker deployment target on this machine; AGENTS.md defines testing
  as `bash -n` for shell changes.

## Plan

1. Write the setup script
   - `debian/docker/turbo/qwen-4-35b-a3b-nvidia-sglang-docker-setup.sh`,
     house sglang structure, RadixArk NVFP4 + marlin backends + triton
     attention/GDN + bf16 indexer/KV + PLE host offload + TP2 + NEXTN MTP +
     qwen4 parsers + instruct chat-template default + non-thinking sampling.
   - Done when the file exists and reads like its neighbors.
2. Syntax-check and flag cross-check
   - `bash -n` on the new script; every flag already verified against the
     cookbook cells or SGLang source above.
   - Done when `bash -n` exits 0.
3. Close the loop
   - Record the real test output, set Status: Executed, report the live-host
     verification as the remaining external step.
   - Done when the doc quotes the observed result.

## Completion Test

`bash -n debian/docker/turbo/qwen-4-35b-a3b-nvidia-sglang-docker-setup.sh`
exits 0. Live checks (on the 3090 host, not runnable here): run the script
from `debian/docker/turbo/`, then `curl -f http://localhost:8000/health`,
`curl -s http://localhost:8000/v1/models` shows `stratus.turbo`, and a chat
completion returns content with empty reasoning_content.

Observed: `bash -n` exited 0 (printed SYNTAX_OK). The live-host checks could
not be run from this machine (no 3090 host / docker deployment target here);
they remain the external verification step.

## Deviations

1. PLE placement moved from pinned host RAM to NVMe file-backed, and a 12 GB
   per-rank HiCache DRAM tier added (user request: run the n-gram table from
   NVMe and spend the freed system RAM on KV cache under TP2).
    - What: `--ple-offload-backend file --ple-offload-dir /opt/models/ple_cache`
      (plus mkdir, volume mount, and pre-boot `rm -f ple_table_*.bin`), and
      `--enable-hierarchical-cache --hicache-size 12 --hicache-write-policy
      write_through` copied from the house thinking deployment. `--ulimit
      memlock=-1` kept for the pinned HiCache pools.
    - Why: frees the ~25 GiB pinned PLE allocation; 12 per rank (24 GB total)
      of host DRAM then mirrors KV + GDN state, matching the house pattern.
      The pre-boot delete is the upstream-documented workaround: rewriting a
      populated sparse table runs at ~17 MB/s (~19 min for 19 GiB) vs GB/s for
      a fresh file. New risk: the file backend requires the device to report
      pageable memory access (HMM on open kernel modules); if the 3090 host
      reports otherwise, startup raises and the fallback is `--ple-offload-
      backend pinned` (which costs the HiCache budget instead). Verified
      precedent: house thinking Next script uses the same file backend on the
      same driver stack; HiCache + hybrid GDN/QSA + NEXTN is verified upstream
      on GB300 and MI355X for the same architecture family.
    - Re-test: `bash -n` exited 0 (SYNTAX_OK) after the edit.
2. First live boot on the 3090 host crashed at CUDA-graph capture: the FP8 PLE
   gather Triton kernel casts to `tl.float8e4nv`, an SM89+ type, so the NVFP4
   export's FP8 n-gram table cannot be gathered on SM86 (user-supplied log).
    - What: added `debian/docker/turbo/fixes/ple_fp8_sm86.py`, a house-style
      in-container patch that rewrites only that kernel branch to load uint8
      and decode e4m3 with integer math; the setup script mounts `fixes/` and
      wraps the launch in `bash -c "python /opt/fixes/ple_fp8_sm86.py && exec
      python -m sglang.launch_server ..."`.
    - Why: no supported configuration avoids the gate (bf16-PLE auto-switch is
      rejected with PLE offload; the bf16 checkpoint exceeds 48 GB VRAM; online
      `nvfp4_online` only supports Blackwell MoE backends; no AWQ/GPTQ INT4
      repack exists yet). The portable decode keeps the 4-bit + NVMe + HiCache
      design intact. Verified locally: the patch regex matches upstream
      qwen4_exp.py exactly once, the patched file compiles, and the decode
      matches reference e4m3fn for all 256 finite byte values; `bash -n` and
      `py_compile` pass. GPU boot remains the external test.
3. Second live boot got past the PLE gather (patch applied) but crashed in the
   QSA packed decode/verify varlen kernel: the vendored FA4 CuTe `pack_gqa`
   epilogue cannot compile for this GQA/head-dim shape on SM86 (user log).
    - What: added `fixes/qsa_decode_sm86.py`, a one-line dispatch widening that
      routes SM86 into the existing portable Triton packed-decode branch
      (`sparse_gqa_packed_decode_triton`, already used on ROCm); the setup
      script now runs both fixes before launch.
    - Why: on SM86 the QSA packed path's other options are all unavailable
      (trtllm=SM100/120, FlyDSL=ROCm, FA2=not shipped), leaving only the broken
      CuTe kernel; the Triton branch is the validated portable equivalent.
      SM90+ keep their kernels. Verified locally: anchor matches once, patched
      file compiles, `bash -n`/`py_compile` pass. GPU boot remains the test.
4. User switched turbo from instruct to thinking-on at the lowest effort.
    - What: `--default-chat-template-kwargs` now
      `{"enable_thinking": true, "reasoning_effort": "low"}` and
      `--preferred-sampling-params` switched to Qwen's thinking preset
      (temp 1.0, top_p 0.95, presence_penalty 0.0).
    - Why: "run turbo with thinking but default to the lowest reasoning level";
      `low` is the lowest level that still thinks (`off` would be instruct).
      Server defaults fill only what a request leaves unset, so clients can
      raise effort or disable thinking per request. `bash -n` passes.
5. Switched the checkpoint from RadixArk NVFP4 to palmfuture GPTQ-Int4 and
   dropped the PLE patch (user approved after comparing the four new GPTQ
   repacks on HF).
    - What: `--model-path palmfuture/Qwen4-35B-A3B-GPTQ-Int4`; removed
      `--fp4-gemm-backend marlin` and the `ple_fp8_sm86.py` fix (file deleted,
      launch now runs only `qsa_decode_sm86.py`); header updated (experts-only
      INT4, BF16 PLE ~38 GiB on NVMe).
    - Why: GPTQ Int4 quantizes only routed experts (sym g128 desc_act off,
      Marlin-compatible) and keeps attention/GDN/indexer/shared/MTP/PLE in
      BF16, so the SM89 fp8-PLE gather gate never triggers and quality is the
      best of the four repacks; the QSA CuTe decode gate is quant-independent
      so its fix stays. `bash -n` passes.
6. GPTQ boot crashed at MoE init: `gptq_kernels.create_moe_runner` asserts
   `get_moe_runner_backend().is_auto()`, but we still passed
   `--moe-runner-backend marlin` (carried over from the NVFP4 config).
    - What: removed `--moe-runner-backend marlin`; the runner stays auto and
      SGLang selects `gptq_marlin` itself (log: "convertible to gptq_marlin").
      Header notes the auto requirement.
    - Why: the GPTQ MoE kernel only accepts auto; forcing marlin (valid for
      NVFP4) is invalid here. `bash -n` passes.
7. Reverted the GPTQ switch back to NVFP4 + MTP (user chose the fastest proven
   config after GPTQ failed to initialize the MTP draft).
    - What: restored the setup script and `fixes/ple_fp8_sm86.py` from bd7afae
      (NVFP4 model, fp4/moe marlin flags, both boot patches, thinking-low and
      thinking sampling retained); QSA fix unchanged.
    - Why: the experts-only GPTQ repacks leave the MTP head BF16 but SGLang
      applies the global GPTQ quant config to the draft MoE, so NEXTN cannot
      initialize (assert `is_auto`, and BF16 weights would not match GPTQ
      params even with auto). NVFP4 + MTP booted and served earlier and keeps
      the ~2-3x speculative decode multiplier. `bash -n` / `py_compile` pass.