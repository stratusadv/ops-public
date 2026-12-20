#!/bin/bash

set -euo pipefail

INSTALL_DIRECTORY=/opt/image-generation
MODEL_REVISION=e7b7dc27f91deacad38e78976d1f2b499d76a294
MODEL_URL=https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/resolve/$MODEL_REVISION
ROCM_INDEX_URL=https://stable.repo.amd.com/rocm/whl-next/
UV=/root/.local/bin/uv

file_verified() {
    [ -f "$1" ] && [ "$(sha256sum "$1" | cut -d ' ' -f 1)" = "$2" ]
}

model_download() {
    local digest path target

    while read -r digest path; do
        target="$INSTALL_DIRECTORY/model/$path"

        if file_verified "$target" "$digest"; then
            continue
        fi

        echo "Downloading $path"
        mkdir -p "$(dirname "$target")"
        curl -sSfL --retry 3 -o "$target.part" "$MODEL_URL/$path"

        if ! file_verified "$target.part" "$digest"; then
            rm -f "$target.part"
            echo "Error: $path does not match its pinned checksum"
            exit 1
        fi

        mv "$target.part" "$target"
    done < <(model_files)
}

model_files() {
    cat <<'EOF'
51a76cb1cf3ed37423a1128c79c22faee8e6fbe7f5aaeb737f0a258930dbaac0  model_index.json
067afb012cef64553a763447d1efd93daeffcc0123ca7e25b09f8de20b90762e  scheduler/scheduler_config.json
214b4c29a0d975e9fddf9994a5673f22cb2c4c5750352f9227c2c3251ebeab40  text_encoder/config.json
4347b1aeed2b2b78bc059920a0b7f5fec71482e1344952b76d7665d638d71f13  text_encoder/generation_config.json
8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea  text_encoder/model-00001-of-00002.safetensors
82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07  text_encoder/model-00002-of-00002.safetensors
06b3d5319b6d76d1a4a2433419180016cfd54ed62d086a5e6567a809f8c82634  text_encoder/model.safetensors.index.json
c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680  tokenizer/added_tokens.json
a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8  tokenizer/chat_template.jinja
8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5  tokenizer/merges.txt
76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd  tokenizer/special_tokens_map.json
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  tokenizer/tokenizer.json
443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0  tokenizer/tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  tokenizer/vocab.json
09733c74a3da6d17dd0a0472a091a8950c7c6935889c32c16cc800ede05029de  transformer/config.json
9f29f9edcfdae452a653ffb51a534ca4decd389952c225724ff3b94042612a6e  transformer/diffusion_pytorch_model.safetensors
0d6dfb69ae95a5e2ac9836284bbb63d8b38ce67b25ba2dff380752b2a10ab948  vae/config.json
ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04  vae/diffusion_pytorch_model.safetensors
EOF
}

model_prune() {
    local listed path relative

    listed=$(model_files | awk '{ print $2 }')

    while IFS= read -r -d '' path; do
        relative=${path#"$INSTALL_DIRECTORY/model/"}

        if ! grep -qxF "$relative" <<< "$listed"; then
            echo "Removing $relative"
            rm -f "$path"
        fi
    done < <(find "$INSTALL_DIRECTORY/model" -type f -print0)

    find "$INSTALL_DIRECTORY/model" -mindepth 1 -type d -empty -delete
}

if [ "$EUID" -ne 0 ]; then
    echo "Error: run this script as root"
    exit 1
fi

if [ ! -f "app.py" ] || [ ! -f "image-generation.service" ]; then
    echo "Error: app.py or image-generation.service not found in current directory"
    exit 1
fi

if ! grep -q '^VLLM_API_KEY=.' /etc/environment; then
    echo "Error: add VLLM_API_KEY=<key> to /etc/environment first"
    exit 1
fi

systemctl stop image-generation 2>/dev/null || true

mkdir -p "$INSTALL_DIRECTORY/model"

"$UV" venv --clear --python /usr/bin/python3 "$INSTALL_DIRECTORY/.venv"

"$UV" pip install \
    --python "$INSTALL_DIRECTORY/.venv/bin/python" \
    --index-url "$ROCM_INDEX_URL" \
    --compile-bytecode \
    "torch[device-gfx1201]==2.14.0+rocm10.1.0"

"$UV" pip install \
    --python "$INSTALL_DIRECTORY/.venv/bin/python" \
    --compile-bytecode \
    accelerate==1.16.0 \
    diffusers==0.43.0 \
    fastapi==0.168.3 \
    numpy==2.5.5 \
    pillow==13.0.0 \
    python-multipart==0.0.37 \
    safetensors==0.8.0 \
    transformers==5.27.1 \
    uvicorn==0.58.0

model_prune
model_download

install -m 0644 app.py "$INSTALL_DIRECTORY/app.py"
install -m 0644 image-generation.service /etc/systemd/system/image-generation.service

systemctl daemon-reload
systemctl enable --now image-generation

echo "Waiting for the model to load"

for _ in $(seq 120); do
    if curl -sf http://127.0.0.1:8004/health > /dev/null; then
        echo "Image generation is running on port 8004"
        exit 0
    fi

    sleep 5
done

echo "Error: the service did not answer within 10 minutes, see journalctl -u image-generation"
exit 1
