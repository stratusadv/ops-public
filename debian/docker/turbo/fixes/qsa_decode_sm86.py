"""Route the QSA packed decode/verify attention to Triton on SM86 (RTX 3090).

The Qwen sparse-attention packed varlen path tries, in order: FlashInfer trtllm
(SM100/SM120 only), ROCm FlyDSL, FA2 (flash_attn, not shipped in the sglang
image), then the vendored FA4 CuTe kernel. On Ampere the first three are
unavailable and the CuTe pack_gqa epilogue fails to compile for this GQA /
head-dim shape. The ROCm branch immediately above uses a plain Triton packed
decode kernel that is architecture-portable; this widens that branch to SM86
so Ampere takes the same validated Triton path. SM90+ keep their existing
kernels unchanged.

Applied in-place to the installed sglang inside the container at boot; the
edit is idempotent and fails loudly if the upstream dispatch no longer matches.
"""

import sys
from pathlib import Path

MARKER = "# qsa-decode-sm86-triton"

OLD = (
    "        if is_hip():\n"
    "            relative_indices = torch.arange(\n"
)
NEW = (
    "        if is_hip() or torch.cuda.get_device_capability()[0] == 8:  " + MARKER + "\n"
    "            relative_indices = torch.arange(\n"
)


def main() -> int:
    import sglang.srt.layers.attention.qwen_sparse_attn_backend as mod

    path = Path(mod.__file__)
    src = path.read_text()
    if MARKER in src:
        print(f"ℹ️ {path.name}: SM86 QSA Triton decode already applied")
        return 0
    if src.count(OLD) != 1:
        print(f"❌ {path.name}: upstream QSA decode dispatch did not match; not patching")
        return 1
    path.write_text(src.replace(OLD, NEW, 1))
    print(f"✅ {path.name}: QSA packed decode now uses Triton on SM86")
    return 0


if __name__ == "__main__":
    sys.exit(main())