#!/bin/bash

# stratus.turbo on 2 x RTX 3090 (48GB VRAM): Qwen4-35B-A3B NVFP4 (4-bit routed
# experts on Marlin W4A16, Ampere-safe since the 3090 has no FP4/FP8 tensor
# cores) served by the SGLang day-0 qwen4 image (Qwen4 support is not in a
# release yet). The checkpoint is ModelOpt MIXED_PRECISION (NVFP4 experts,
# FP8 n-gram PLE table, everything else BF16), so --quantization stays unset
# and auto-resolves to modelopt_mixed. The ~19 GiB FP8 PLE table is file-backed
# on NVMe (/opt/models/ple_cache): the gather kernel reads rows through host
# page tables, which needs a device reporting pageable memory access (HMM on
# the open kernel modules, the same driver stack the thinking Next deployment
# uses); hot pages stay in page cache, capped at 8 GiB by default. Stale
# ple_table_*.bin files are deleted before each boot because rewriting a
# populated table runs at ~17 MB/s (~19 min) while a fresh sparse file fills
# at GB/s. The freed host RAM goes to the HiCache DRAM tier: --hicache-size 12
# is PER TP RANK (24 GB total under TP2 holding KV + GDN state shards),
# write_through mirrors every new page so evicted sessions reload over PCIe
# instead of re-prefilling; the NEXTN draft's host mirror adds ~1-2 GB per rank
# on top, so do not raise 12 past ~20 on the 64 GB host. --ulimit memlock=-1
# covers the pinned HiCache pools. The experts shard over TP2 (~13.5 GiB/GPU).
# QSA indexer
# and KV stay bfloat16 (the fp8 indexer needs SM90+); attention and GDN run on
# triton (the flashinfer GDN auto-default applies only to SM100). Thinking is
# ON but defaults to the lowest effort (reasoning_effort low) for fast turns;
# clients can raise it per request. Qwen's thinking sampling preset is applied
# server-side. MTP (NEXTN 3/1/4) from the in-checkpoint BF16 head, triton
# MoE runner for the draft; DFlash2 needs a build newer than the published
# qwen4 image. Context 65536, chunked prefill 2048, 16 concurrent. SM86 is not
# an upstream-verified platform for Qwen4, so the first boot on the host is
# the real test. The FP8 PLE gather kernel upstream casts to tl.float8e4nv
# (SM89+ only); fixes/ple_fp8_sm86.py rewrites that one branch to a portable
# uint8 e4m3 decode at container start so the table gathers on Ampere. The QSA
# packed decode/verify varlen kernel (CuTe FA4) also fails on SM86;
# fixes/qsa_decode_sm86.py routes Ampere to the portable Triton packed decode.

# Source system environment variables (including HF_TOKEN from /etc/environment)
if [ -f /etc/environment ]; then
    set -a
    source /etc/environment
    set +a
fi

source ../sh/vllm-docker-stop-and-remove.sh

# Ensure the NVMe offload directory for the N-gram / PLE table exists
mkdir -p /opt/models/ple_cache
rm -f /opt/models/ple_cache/ple_table_*.bin

docker pull lmsysorg/sglang:qwen4

docker run -d --restart unless-stopped --gpus all \
  --name vllm \
  --label autoheal=true \
  --privileged --ipc=host -p 8000:8000 \
  --ulimit memlock=-1 \
  --health-cmd='curl -f http://localhost:8000/health || exit 1' \
  --health-interval=15s \
  --health-timeout=5s \
  --health-retries=3 \
  --health-start-period=900s \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e HF_TOKEN="${HF_TOKEN}" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v /opt/models/ple_cache:/opt/models/ple_cache \
  -v "$(pwd)/fixes:/opt/fixes:ro" \
  lmsysorg/sglang:qwen4 \
  bash -c "python /opt/fixes/ple_fp8_sm86.py && python /opt/fixes/qsa_decode_sm86.py && exec python -m sglang.launch_server \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --served-model-name 'stratus.turbo' \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000 \
  --tp-size 2 \
  --disable-custom-all-reduce \
  --fp4-gemm-backend marlin \
  --moe-runner-backend marlin \
  --attention-backend triton \
  --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend triton \
  --qsa-indexer-dtype bfloat16 \
  --kv-cache-dtype bfloat16 \
  --mamba-ssm-dtype bfloat16 \
  --mamba-radix-cache-strategy extra_buffer \
  --max-mamba-cache-size 128 \
  --page-size 64 \
  --ple-offload-embedding \
  --ple-offload-backend file \
  --ple-offload-dir /opt/models/ple_cache \
  --enable-hierarchical-cache \
  --hicache-size 12 \
  --hicache-write-policy write_through \
  --mem-fraction-static 0.85 \
  --context-length 65536 \
  --chunked-prefill-size 2048 \
  --max-running-requests 16 \
  --cuda-graph-max-bs-decode 16 \
  --cuda-graph-backend-prefill disabled \
  --schedule-conservativeness 0.5 \
  --weight-loader-drop-cache-after-load \
  --enable-cache-report \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --speculative-moe-runner-backend triton \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --default-chat-template-kwargs '{\"enable_thinking\": true, \"reasoning_effort\": \"low\"}' \
  --preferred-sampling-params '{\"temperature\": 1.0, \"top_p\": 0.95, \"top_k\": 20, \"min_p\": 0.0, \"presence_penalty\": 0.0, \"repetition_penalty\": 1.0}'"

source ../sh/vllm-docker-restart-service-install.sh