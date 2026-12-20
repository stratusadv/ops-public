# stratus ops

Root-run bash scripts that provision and deploy **vLLM** (OpenAI-compatible) LLM inference servers on Debian/Proxmox hosts with NVIDIA or AMD GPUs. No application code, build system, or CI — checking a change means `bash -n <script>` (and validating any YAML you touch).

## Layout (all under `debian/`)

- **`os-nvidia-setup.sh` / `os-amd-setup.sh`** — base host provisioning: 64 GB swap, apt packages, `uv`, then the GPU stack (NVIDIA installs CUDA via a local `.run`, skipped if `nvidia-smi` exists; AMD installs `amdgpu-dkms` + ROCm). Hosts are Proxmox VMs.
- **`vllm/`** — native (non-Docker) vLLM in a venv: install entry points (`install-vllm-stable.sh` / `...-nightly.sh`), systemd units, per-endpoint `configs/` (`thinking`, `turbo`, `coder`, `instant`, `listen`), and `fixes/`.
- **`docker/`** — Docker deployment: GPU container-toolkit setup, `autoheal`, `sh/` helpers, restart units, one `*-vllm-docker-setup.sh` per model under `thinking/`, `turbo/`, and `listen/`, and `speakers/` (pyannote speaker diarization on port 8001, deployed beside `listen`).
- **`background-removal/`**: BiRefNet background removal for photos on port 8003, native on an AMD gfx1201 host: a venv under `/opt/background-removal` and a systemd unit.
- **`image-generation/`**: Z-Image Turbo image generation from a prompt, and changes to an existing image, on port 8004, native on an AMD gfx1201 host beside background removal: a venv under `/opt/image-generation` and a systemd unit.
- **`nvidia/power-service/`** — enables `nvidia-smi -pm 1` and caps power at 350 W.
- **`development/`**, **`hugging_face/`**, **`pve-root-resize.sh`** — dev tooling, an HF cache wipe, and a destructive Proxmox LVM resize (requires an empty node).

## Deploying

Single instance per host: the container **and** the service are both named `vllm` on port **8000**, and the served model is `stratus.<endpoint>` (matching the `configs/` subdirectory).

- **Native (venv)** — copy a config from `vllm/configs/<endpoint>/` to `/root/vllm-config.yml`, then run `vllm/install-vllm-stable.sh` (or `...-nightly.sh`) **from the `vllm/` directory** (the sub-steps use relative paths).
- **Docker** — from its own directory, run the model's `debian/docker/<endpoint>/<model>-...-vllm-docker-setup.sh`. It stops/removes any existing `vllm` container, pulls the image, and starts the new one.

On the listen host, also run `debian/docker/speakers/pyannote-speakers-docker-setup.sh` from its directory; the public proxy must route `/v1/audio/diarization` to port 8001.

Both end by arming a daily restart timer. Recovery is deliberately triple-redundant: systemd `Restart=always`, a daily randomized restart, and the `autoheal` container reacting to the `/health` probe.

For background removal, add `VLLM_API_KEY` to `/etc/environment`, then run `debian/background-removal/birefnet-background-removal-setup.sh` as root from its directory. The service refuses to start without the key. LiteLLM routes `/v1/images/background-removal` to port 8003 through a pass-through endpoint, so the Caddy proxy needs no change.

For image generation, add `VLLM_API_KEY` to `/etc/environment`, then run `debian/image-generation/z-image-turbo-image-generation-setup.sh` as root from its directory. It uses GPU 1, so it runs beside background removal on a host with two GPUs, and LiteLLM routes `/v1/images/image-generation` to port 8004 the same way.

For conventions, gotchas, and per-script detail see [`AGENTS.md`](AGENTS.md).
