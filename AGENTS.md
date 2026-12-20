# AGENTS.md

This is an ops repository: a collection of root-run bash provisioning and deployment scripts for running vLLM (OpenAI-compatible) LLM inference servers on Debian/Proxmox hosts with NVIDIA or AMD GPUs. There is no application code, no build system, no test suite, and no CI. "Testing" a change means syntax-checking the shell (`bash -n script.sh`) and, where relevant, validating YAML configs.

## Directory layout

Everything lives under `debian/`:

- `os-nvidia-setup.sh` / `os-amd-setup.sh` — base host provisioning: 64 GB swapfile, apt packages, `uv` (Astral), then GPU stack. NVIDIA path installs CUDA 13.3.1 (driver 610.43.02) via local `.run` installer, skipped if `nvidia-smi` exists. AMD path installs `amdgpu-dkms` + full ROCm 7.2.4 (noble) and `modprobe amdgpu`. Both install `proxmox-headers-$(uname -r)` — hosts are Proxmox VMs.
- `vllm/` — native (non-Docker) vLLM deployment
  - `install-vllm-stable.sh` / `install-vllm-nightly.sh` — entry points; they `source ./sh/environment-setup.sh`, `./sh/vllm-{stable,nightly}-install.sh`, `./sh/vllm-service-install.sh` in that order.
  - `sh/` — the actual steps (see below).
  - `vllm.sh` — what systemd runs: activates `/root/vllm-venv`, runs `vllm serve --config /root/vllm-config.yml --trust-remote-code --enable-prefix-caching --enable-chunked-prefill`. Commented-out env vars (NCCL debug, `VLLM_LOGGING_LEVEL=DEBUG`, P2P toggles) are the debugging knobs.
  - `vllm.service` / `vllm-restart.service` / `vllm-restart.timer` — systemd units.
  - `configs/` — vLLM serve configs as YAML, grouped by served endpoint: `thinking/`, `turbo/`, `coder/`, `instant/`, `listen/`.
  - `fixes/` — monkey-patches applied by copying files into the installed venv or to `/root/` (see Gotchas).
  - `usage.md` — **out of date**: it references `install-vllm.sh`, which no longer exists (split into stable/nightly).
- `docker/` — Docker-based deployment
  - `nvidia-container-toolkit-setup.sh` / `amd-container-toolkit-setup.sh` — Docker CE + GPU container toolkit, `nvidia-ctk`/`amd-ctk runtime configure`, restart docker.
  - `autoheal-docker-setup.sh` — runs `willfarrell/autoheal`; it watches and restarts any container labeled `autoheal=true` (all vLLM setup scripts apply that label).
  - `sh/vllm-docker-stop-and-remove.sh` — `docker stop vllm && docker container rm vllm`.
  - `sh/speakers-docker-stop-and-remove.sh` — the same for the `speakers` container; it never touches `vllm`.
  - `sh/vllm-docker-restart-service-install.sh` — installs the weekly restart timer (see below).
  - `vllm-docker-restart.service` / `vllm-docker-restart.timer` — oneshot `docker restart vllm`, Sunday 01:00 (+ up to 2 h jitter).
  - `thinking/`, `turbo/`, `listen/` — one setup script per model deployment: `*-vllm-docker-setup.sh` (vLLM) or `*-sglang-docker-setup.sh` (SGLang, `thinking/`; `stratus.thinking` on 2 x RTX 6000 Pro Blackwell via `lmsysorg/sglang:latest`, Qwen3.8-27B-FP8, `--tp-size 2` — chosen over DP2 because the LB cannot pin sessions: one shared radix tree per host means every turn of a session hits the same cache regardless of how the LB scatters hosts, the only server-side lever on hit rate (costs: per-token allreduce over the PCIe-only link, and one big prefill stalls all host decodes), 256K context, thinking on, DFLASH spec from the incoai Qwen3.8-27B-DFlash2 bf16 head (block 8; keep it bf16, not a W4A16/FP8 repack), bf16 mamba state capped at 128 slots (one pool per host under TP2; 128/4 = 32 concurrent), extra_buffer radix cache, 12 GB HiCache host tier *per rank* (24 GB total under TP2 — it sizes per-rank shards, do not double it when raising TP; realistic ceiling ~20 per rank / ~50 GB total), plus the DFLASH draft-KV host mirror on top (~2.8 GB per rank; ~30 GB pinned host RAM total). `--weight-loader-drop-cache-after-load` (fadvise DONTNEED per shard) frees the checkpoint page cache so that fits a 64 GB box — the first TP2 boot OOMed on the draft sidecar without it — the host tier mirrors KV *and* GDN state. `--enable-cache-report` is set: without it the OpenAI API always returns `prompt_tokens_details=null`, so agent clients read 0 cached tokens regardless of actual cache hits.
  - `listen/Dockerfile` + `config.yml` — locally built image (`stratus/listen`): `vllm/vllm-openai` base plus `vllm[audio]` for Qwen3-ASR.
  - `speakers/` — speaker diarization deployed beside `stratus.listen`; not vLLM. `Dockerfile` (`python:3.12-slim`, ffmpeg, pinned `pyannote.audio`/FastAPI/uvicorn), `app.py` (`GET /health`; `POST /v1/audio/diarization` takes one multipart file field named `file` and no other fields, and returns `{"turns": [{"speaker", "start", "end"}]}` from `pyannote/speaker-diarization-community-1`'s exclusive, non-overlapping output), and `pyannote-speakers-docker-setup.sh`. Container `speakers` on port **8001** with the same autoheal label and `/health` probe as vLLM. It checks `Authorization: Bearer $VLLM_API_KEY` before it reads the body (no key set means no auth, like vLLM), answers 413 as soon as the body passes 2 GiB, decodes any ffmpeg-readable upload to 16 kHz mono, caps recordings at 6 hours, and runs one request at a time on the GPU.
- `background-removal/`: BiRefNet background removal for photos, native (non-Docker) on an AMD gfx1201 host, on port **8003**.
  - `birefnet-background-removal-setup.sh`: run it as root from this directory after `VLLM_API_KEY` is in `/etc/environment`. It builds `/opt/background-removal/.venv` with torch from AMD's ROCm wheel index (the `device-gfx1201` extra, so another GPU needs another extra), downloads `ZhengPeng7/BiRefNet` at a pinned revision into `/opt/background-removal/model`, and checks every file against pinned SHA-256 sums, because `trust_remote_code` runs the repository's `birefnet.py`. Then it installs and starts the unit and waits for `/health`. A rerun rebuilds the venv and keeps a model that still matches its sums.
  - `app.py`: `GET /health`, and `POST /v1/images/background-removal`, which takes one multipart file field named `image` (JPEG, PNG, or WebP; at most 64 MiB, 67,108,864 pixels, and 16,383 pixels a side) and returns the photo upright, with EXIF orientation applied, as a lossless RGBA WebP whose alpha channel is the cutout. Visible RGB values are unchanged, pixels with alpha 0 lose their RGB, and an RGB ICC profile is kept. `X-Cutout-Coverage` is the share of the model's 1024 x 1024 output with alpha of at least 0.5. `X-Cutout-Confidence` is 1 minus the share with alpha between 0.1 and 0.9 divided by the coverage, and 0 when the coverage is under 0.01 or over 0.99, so a caller can send low-confidence cutouts to manual review. Unlike speakers, it refuses to start when `VLLM_API_KEY` is empty. Like speakers, it checks the key before it reads the body and counts the body as it arrives. BiRefNet runs in fp16 on GPU 0, one inference at a time, while up to two requests decode and encode. On the host a 960 x 720 photo takes about 130 ms and a 12-megapixel photo about 0.55 s.
  - `background-removal.service`: sets `HIP_VISIBLE_DEVICES=0` and runs sandboxed (`ProtectSystem=strict`, `ProtectHome`, `PrivateTmp`, `NoNewPrivileges`). The MIOpen, comgr, and Hugging Face module caches live in `/var/cache/background-removal`, so a restart is ready in about 8 s.
  - Routing: LiteLLM reaches it through a pass-through endpoint, so the Caddy proxy needs no change. The endpoint has path `/v1/images/background-removal`, target `http://<host>:8003/v1/images/background-removal`, subpaths off, and a header `Authorization: Bearer <VLLM_API_KEY>`. A caller's key or team needs `"allowed_passthrough_routes": ["/v1/images/background-removal"]` in its metadata JSON. Only a proxy admin can set it. The key's own `allowed_passthrough_routes` field needs LiteLLM Enterprise, so it goes in the metadata JSON instead. Saving that JSON replaces all of it, so keep the other entries.
- `nvidia/power-service/` — installs `nvidia-power.service` (oneshot, after `nvidia-persistenced`, `RemainAfterExit=yes`) which runs `nvidia-smi -pm 1` and caps power at 350 W (`nvidia-smi -pl 350`).
- `hugging_face/remove-all-hub-data.sh` — wipes `~/.cache/huggingface/hub`.
- `pve-root-resize.sh` — **destructive** Proxmox node LVM surgery: removes `/dev/pve/data` LV, resizes root to 500 G, `resize2fs`, recreates `data` thinpool. Requires an empty node (it prompts for confirmation).
- `development/setup-remote-development.sh` — dev-tooling install: git/gh/lazygit/helix (builds hx grammars), `uv tool install ruff ty python-lsp-server`.

## How a deployment works

Two parallel paths, both single-instance per host (container and service are always named `vllm`; port 8000):

**Native (vLLM in a venv):**
1. Copy a config from `vllm/configs/<endpoint>/` to `/root/vllm-config.yml` (the venv install refuses to run without it).
2. Run `install-vllm-stable.sh` (or nightly) **from the `vllm/` directory** — the sub-steps use relative `./sh/` paths and assume the config units (`vllm.sh`, `*.service`) are in the CWD.
3. `environment-setup.sh` interactively prompts for a Hugging Face token, then writes `HF_TOKEN=...` and `UV_TORCH_BACKEND=cu130` into `/etc/environment` and exits if no token is set. The service reads it via `EnvironmentFile=-/etc/environment`.
4. Install steps create `/root/vllm-venv` with `uv` (stable pins `--python 3.12`; nightly installs `vllm --pre` from `wheels.vllm.ai/nightly/cu130` + pytorch cu130 wheel indexes with `--index-strategy unsafe-best-match`, plus flashinfer for cu130). Both also install `qwen-asr[vllm]` and `vllm[audio]` — ASR support is expected even on text deployments.
5. Service install copies `vllm.sh` → `/usr/local/bin/`, units → `/etc/systemd/system/`, then starts with `rm -rf /dev/shm/*` in between (intentional: clears stale shared memory for vLLM's multiproc workers).

**Docker:**
1. Run the model-specific `*-vllm-docker-setup.sh`. It sources stop-and-remove, pulls the image (`vllm/vllm-openai:latest` for NVIDIA, `vllm/vllm-openai-rocm:latest` for AMD), then `docker run -d` with model name + flags inline (no compose). The `listen/` script instead builds the local image and passes `HF_TOKEN`/`VLLM_API_KEY` env vars, mounting its `config.yml` read-only.
2. Ends by sourcing the restart-timer install.

**Recovery/ops model (intentional, don't "fix"):** three redundant restart mechanisms run on purpose to shed memory and recover from hangs — systemd `Restart=always` (15 s), a randomized restart timer (up to 2 h `RandomizedDelaySec=7200` jitter; native: daily 10:00, docker: Sunday 01:00, `docker restart vllm`), and the autoheal container reacting to the `--health-cmd='curl -f http://localhost:8000/health'` probe (600 s start period).

## Conventions

- Scripts are bash, run as root on the target host (root/EUID checks in some, not all). Only the Docker toolkit setup scripts and the listen setup script use `set -e`/`set -euo pipefail`; the rest tolerate individual command failures — new scripts should match the surrounding style, not silently add strict mode that changes behavior.
- CWD matters: sub-steps are sourced with relative paths (`./sh/...`, `../sh/...`), so entry scripts must be executed from their own directory.
- Endpoint naming: `served-model-name` is always `stratus.<endpoint>` and matches the `configs/` subdirectory name (`stratus.thinking`, `stratus.turbo`, `stratus.coder`, `stratus.instant`, `stratus.listen`). Config filenames are roughly `<model>-<quantization>-config.yml`.
- User-facing `echo` output uses emoji status markers (✅ ❌ ℹ️) — house style.
- NVIDIA vs AMD differences are structural, not cosmetic: AMD container runs need `--device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render`, `--network=host` (no `-p` port mapping), and a block of RCCL/NCCL env vars (`NCCL_P2P_DISABLE=1`, `NCCL_SOCKET_IFNAME=lo`, etc.) plus `--enforce-eager`. NVIDIA runs just use `--gpus all -p 8000:8000`.
- `vllm/configs/thinking/` and `coder/` configs carry hardware notes in comments (e.g. "2 x NVIDIA RTX 6000 Pro Blackwell", "Blackwell High VRAM") — keep such notes when editing configs.
- GPU memory utilization runs high (0.85–0.96) and `max-model-len` is usually 262144 for thinking/turbo; speculative decoding (`speculative-config` with `mtp`/`dspark`/`dflash`) is a common tuning knob. The `dflash` method takes a DFlash2 draft *head* repo in `model` (e.g. `incoai/Qwen3.8-27B-DFlash2` or `ProCreations/Ternary-Bonsai-2-27B-DFlash2` — same `DFlash2DraftModel` architecture, loaded from the repo's `model.safetensors`; the head must be **unquantized** on vLLM 0.30: the dflash loader slices the raw `qkv_proj.weight` to build fused KV buffers and quantized (W4A16/FP8) linears don't expose it, so quantized repacks like `syvai/Qwen3.8-27B-DFlash2-W4A16` crash the engine at startup — upstream main has a quantized fallback, so they work on newer vLLM; the GGUF variants are for llama.cpp and won't load); `num_speculative_tokens` should match the draft's tested default (7 for incoai, 3 for the ProCreations r2-dflash head).
- FP8 **compute** (GEMM) only runs on Ada/Blackwell (SM 8.9+), but FP8 **KV cache** is a storage dtype (dequantized to bf16 before attention) and works on Ampere. `turbo/qwen-3-8-27b-nvidia-vllm-docker-setup.sh` is the 3090 reference: Qwen3.8-27B AWQ INT4 + `incoai/Qwen3.8-27B-DFlash2` (instruct mode, TP2, 64K context, `--kv-cache-dtype fp8` for 2x KV compression, ~32 KiB/token, and `--mamba-ssm-cache-dtype bfloat16`). `--kv-cache-dtype turboquant_4bit_nc` (~3.8x, 4-bit K/V) is the alternative when long single sessions matter more than concurrency. Qwen3.8-27B is a hybrid GDN model (48 linear-attention + 16 full-attention layers): each concurrent session also holds ~150 MB of fp32 recurrent state that `--kv-cache-dtype` does not touch, so on that model concurrency is state-bound and `--mamba-ssm-cache-dtype bfloat16` (halves the fp32 recurrent state; v0.30+ honors an explicit override of the HF config's `float32` pin with a one-line warning) and `--gpu-memory-utilization` are the bigger levers than the KV dtype.

## Gotchas

- `debian/vllm/fixes/minimax/apply-minimax-fix.sh` copies the parser into `~/vllm-venv/lib/python3.13/site-packages/...`, but the **stable** install creates the venv with `--python 3.12`. The fix only matches a python3.13 (nightly/default) venv; verify the actual venv python before applying.
- `fixes/gemma/tool_chat_template_gemma4.jinja` is referenced by configs as `chat-template: /root/tool_chat_template_gemma4.jinja` — it must be copied to `/root/` by hand first ("Need to download Gemma 4 Template" comments mark which configs require it).
- `docker/sh/vllm-docker-restart-service-install.sh` copies the units with `cp ../vllm-docker-restart.*`, a CWD-relative path that only resolves to `docker/` when run from a model subdirectory (`docker/thinking/` etc., the convention for the entry scripts). Run it from `docker/` itself and `cp` fails with a broken timer.
- `vllm/usage.md` is stale (`install-vllm.sh` does not exist).
- `vllm/configs/listen/qwen3-asr-2b-config.yml` names a "2b" model but points at `Qwen/Qwen3-ASR-1.7B`; `docker/listen/config.yml` does the same.
- The HF token is stored in plaintext in `/etc/environment` — treat that file as secret material; never log or echo its contents.
- The `docker run` containers are all named `vllm`; deploying a second model on the same host requires running the new setup script first (it stops/removes the old container) — they are mutually exclusive by design.
- `environment-setup.sh` is interactive (`read -sp` for the token); it hangs if run non- interactively without a pre-set `HF_TOKEN` in `/etc/environment` (it re-reads the file before exiting).
- `os-nvidia-setup.sh` downloads a ~large CUDA `.run` into the CWD and reuses it if present; same pattern in the AMD script.
- The deepseek "optimized" docker setup (`docker/thinking/deep-seek-v4-flash-0731-optimized-vllm-docker-setup.sh`) contains a **malformed** `--reasoning-config` JSON value (unbalanced quotes) — do not copy that line as a template.

## Verifying changes

On a live host, the relevant checks are:

```bash
systemctl status vllm                      # native deployment
curl -f http://localhost:8000/health       # either deployment
curl -s http://localhost:8000/v1/models    # served-model-name check
journalctl -u vllm -f                      # native logs
docker logs vllm                           # docker logs
systemctl list-timers vllm-restart.timer   # daily restart armed
nvidia-smi / rocminfo                      # GPU stack
systemctl status background-removal        # background removal
curl -f http://localhost:8003/health       # background removal
```
