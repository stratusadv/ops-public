#!/bin/bash

set -euo pipefail

INSTALL_DIRECTORY=/opt/image-generation
MODEL_REVISION=f332072aa78be7aecdf3ee76d5c247082da564a6
MODEL_URL=https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/resolve/$MODEL_REVISION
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
    done <<'EOF'
18a90e1bc117a29a8b7961bb200c86ff0b9704609e87c7171511dc724fcdc9d3  model_index.json
3b979ab0956e4f5e8d02ec409ac6a4ece1555191d15bd10788fdc85fea5d13fc  scheduler/scheduler_config.json
8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a  text_encoder/config.json
2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2  text_encoder/generation_config.json
328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223  text_encoder/model-00001-of-00003.safetensors
6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5  text_encoder/model-00002-of-00003.safetensors
7ca841ee75b9c61267c0c6148fd8d096d3d21b6d3e161256a9b878154f91fc52  text_encoder/model-00003-of-00003.safetensors
6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2  text_encoder/model.safetensors.index.json
8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5  tokenizer/merges.txt
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  tokenizer/tokenizer.json
d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101  tokenizer/tokenizer_config.json
ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910  tokenizer/vocab.json
06d49d1ae533f825c4704cc616fc8bc7826e9d449dde292cc7a95163c69af24a  transformer/config.json
95facd593e2549e8252acb571c653d57f7ddb7f1060d4e81712f152555a88804  transformer/diffusion_pytorch_model-00001-of-00003.safetensors
a4bbe43ee184a1fb5af4b412d27555f532893bdc3165b1149e304ed82b5d7015  transformer/diffusion_pytorch_model-00002-of-00003.safetensors
aba4e37a590e63210878160a718d916d80398f4e1f78ab6c9b2b2a00d92769fa  transformer/diffusion_pytorch_model-00003-of-00003.safetensors
182a119d8018bfc61c9a62685a384af3b7d4a2f8aabbe766e07c9e1eda5b97ab  transformer/diffusion_pytorch_model.safetensors.index.json
e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd  vae/config.json
f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3  vae/diffusion_pytorch_model.safetensors
EOF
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
