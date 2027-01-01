#!/bin/bash
# Run as the SSH user. Only OS provisioning and power management require sudo.
set -euo pipefail
cd "$HOME/AssetInk"
exec 9>.prepare.lock
flock -n 9 || exit 1
phase() { echo "$1" > .phase.new; mv .phase.new .phase; }
trap 'phase failed' ERR
export DEBIAN_FRONTEND=noninteractive
if ! command -v nvidia-smi >/dev/null || ! sudo modprobe nvidia_uvm || ! nvidia-smi -L | grep -q 'NVIDIA A100'; then
  phase driver
  sudo apt-get -o Acquire::Retries=3 update -qq
  sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    "linux-modules-nvidia-580-server-$(uname -r)" nvidia-headless-no-dkms-580-server \
    nvidia-utils-580-server python3-venv
  sudo depmod -a
  phase reboot
  sudo shutdown -r now
  exit
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
phase packages
signature=$(sha256sum experiments/requirements-gpu.txt server/studio/prepare.sh | sha256sum)
if [[ ! -x .venv-gpu/bin/python || "$signature" != "$(cat .installed 2>/dev/null || true)" ]]; then
  python3 -m venv .venv-gpu
  .venv-gpu/bin/python -m pip install -q --upgrade pip
  .venv-gpu/bin/python -m pip install -q --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.6.0 torchvision==0.21.0
  .venv-gpu/bin/python -m pip install -q -r experiments/requirements-gpu.txt
  echo "$signature" > .installed
fi
.venv-gpu/bin/python -c 'import torch; print(torch.cuda.get_device_name(0)); assert "A100" in torch.cuda.get_device_name(0); torch.zeros(1,device="cuda")'
phase model
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=100 HF_HUB_ETAG_TIMEOUT=30
serve() {
  .venv-gpu/bin/python -u -m server.gpu_server --host 127.0.0.1 --port 8000 \
    --backend diffusers --dtype bf16 --presets-path experiments/presets/mvp_inference_presets.json \
    --preload-ip-adapter background --preview-preset nonlcm_karras_fast --enable-texture-prior "$@"
}
serve
