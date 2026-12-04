"""Make the Qwen4 FP8 PLE gather kernel runnable on SM86 (RTX 3090).

The upstream kernel casts the table pointer to tl.float8e4nv, a Triton type
that only exists on SM89+. On Ampere the compile fails at CUDA-graph capture.
This rewrites just that branch to load the e4m3 bytes as uint8 and decode them
with integer/float math (sign / exponent / mantissa), which every arch supports.
The decode is exact for all finite e4m3fn values; the table never holds NaN.

Applied in-place to the installed sglang inside the container at boot; the
edit is idempotent and fails loudly if the upstream kernel no longer matches.
"""

import re
import sys
from pathlib import Path

MARKER = "# ple-fp8-sm86-portable-decode"

OLD_BLOCK = re.compile(
    r"(    if is_fp8:\n"
    r"        weight_ptr = weight_ptr\.to\(tl\.int64\)\.to\(tl\.pointer_type\(tl\.float8e4nv\)\)\n"
    r"    else:\n"
    r"        weight_ptr = weight_ptr\.to\(tl\.int64\)\.to\(tl\.pointer_type\(tl\.bfloat16\)\)\n"
    r"    values = tl\.load\(\n"
    r"        weight_ptr \+ local_idx \* embedding_dim \+ offsets,\n"
    r"        mask=mask,\n"
    r"        other=0\.0,\n"
    r"    \)\.to\(tl\.bfloat16\)\n)"
)

NEW_BLOCK = (
    "    if is_fp8:  " + MARKER + "\n"
    "        byte_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))\n"
    "        raw = tl.load(\n"
    "            byte_ptr + local_idx * embedding_dim + offsets,\n"
    "            mask=mask,\n"
    "            other=0,\n"
    "        ).to(tl.int32)\n"
    "        sign = tl.where((raw & 0x80) != 0, -1.0, 1.0)\n"
    "        exp = (raw >> 3) & 0xF\n"
    "        mant = (raw & 0x7).to(tl.float32)\n"
    "        mag = tl.where(\n"
    "            exp == 0,\n"
    "            mant * 0.001953125,\n"
    "            (1.0 + mant * 0.125) * tl.exp2((exp - 7).to(tl.float32)),\n"
    "        )\n"
    "        values = (sign * mag).to(tl.bfloat16)\n"
    "    else:\n"
    "        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))\n"
    "        values = tl.load(\n"
    "            weight_ptr + local_idx * embedding_dim + offsets,\n"
    "            mask=mask,\n"
    "            other=0.0,\n"
    "        ).to(tl.bfloat16)\n"
)


def main() -> int:
    import sglang.srt.models.qwen4_exp as mod

    path = Path(mod.__file__)
    src = path.read_text()
    if MARKER in src:
        print(f"ℹ️ {path.name}: SM86 PLE decode already applied")
        return 0
    patched, count = OLD_BLOCK.subn(NEW_BLOCK, src, count=1)
    if count != 1:
        print(f"❌ {path.name}: upstream PLE gather kernel did not match; not patching")
        return 1
    path.write_text(patched)
    print(f"✅ {path.name}: FP8 PLE gather now decodes e4m3 portably (SM86-safe)")
    return 0


if __name__ == "__main__":
    sys.exit(main())