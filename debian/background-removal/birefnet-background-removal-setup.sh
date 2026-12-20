#!/bin/bash

set -euo pipefail

INSTALL_DIRECTORY=/opt/background-removal
MODEL_REVISION=e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4
MODEL_URL=https://huggingface.co/ZhengPeng7/BiRefNet/resolve/$MODEL_REVISION
ROCM_INDEX_URL=https://stable.repo.amd.com/rocm/whl-next/
UV=/root/.local/bin/uv

model_verify() {
    (
        cd "$INSTALL_DIRECTORY/model" && sha256sum --check --quiet --status - <<'EOF'
e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52  BiRefNet_config.py
208771ae626f653d64128fbf2d6ac9f8e645c5cc5e286258a73ec3322bbfe5ef  birefnet.py
c97ea21569daf66b205491a4635147dd3bc42c7c168b89d7d75b53f67ef548ae  config.json
9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154  model.safetensors
EOF
    ) 2>/dev/null
}

if [ "$EUID" -ne 0 ]; then
    echo "Error: run this script as root"
    exit 1
fi

if [ ! -f "app.py" ] || [ ! -f "background-removal.service" ]; then
    echo "Error: app.py or background-removal.service not found in current directory"
    exit 1
fi

if ! grep -q '^VLLM_API_KEY=.' /etc/environment; then
    echo "Error: add VLLM_API_KEY=<key> to /etc/environment first"
    exit 1
fi

systemctl stop background-removal 2>/dev/null || true

mkdir -p "$INSTALL_DIRECTORY/model"

"$UV" venv --clear --python /usr/bin/python3 "$INSTALL_DIRECTORY/.venv"

"$UV" pip install \
    --python "$INSTALL_DIRECTORY/.venv/bin/python" \
    --index-url "$ROCM_INDEX_URL" \
    --compile-bytecode \
    "torch[device-gfx1201]==2.14.0+rocm10.1.0" \
    "torchvision[device-gfx1201]==0.29.0a0+rocm10.1.0"

"$UV" pip install \
    --python "$INSTALL_DIRECTORY/.venv/bin/python" \
    --compile-bytecode \
    einops==0.8.2 \
    fastapi==0.168.3 \
    kornia==0.9.2 \
    numpy==2.5.5 \
    pillow==13.0.0 \
    python-multipart==0.0.37 \
    safetensors==0.8.0 \
    timm==1.0.32 \
    transformers==5.27.1 \
    uvicorn==0.58.0

if ! model_verify; then
    echo "Downloading BiRefNet at revision $MODEL_REVISION"

    for file in BiRefNet_config.py birefnet.py config.json model.safetensors; do
        curl -sSfL -o "$INSTALL_DIRECTORY/model/$file" "$MODEL_URL/$file"
    done

    if ! model_verify; then
        echo "Error: the downloaded model files do not match their pinned checksums"
        exit 1
    fi
fi

install -m 0644 app.py "$INSTALL_DIRECTORY/app.py"
install -m 0644 background-removal.service /etc/systemd/system/background-removal.service

systemctl daemon-reload
systemctl enable --now background-removal

echo "Waiting for the model to load"

for _ in $(seq 60); do
    if curl -sf http://127.0.0.1:8003/health > /dev/null; then
        echo "Background removal is running on port 8003"
        exit 0
    fi

    sleep 5
done

echo "Error: the service did not answer within 5 minutes, see journalctl -u background-removal"
exit 1
