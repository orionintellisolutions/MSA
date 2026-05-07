#!/usr/bin/env bash
# One-shot setup for MSA-4B on a fresh RunPod (PyTorch 2.6 + CUDA 12 template).
# Run from inside the cloned MSA repo: bash setup_runpod.sh
set -euo pipefail

if ! command -v conda >/dev/null 2>&1; then
    echo "Conda not found — using system python + venv instead"
    python3 -m venv .venv
    source .venv/bin/activate
else
    conda create -n msa python=3.12 -y
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate msa
fi

pip install --upgrade pip
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -U "huggingface_hub==0.31.4"

mkdir -p ckpt
huggingface-cli download EverMind-AI/MSA-4B --local-dir ckpt/MSA-4B --resume-download

echo
echo "Setup done. Smoke test:"
echo "  python inference.py --question 'Who founded EverMind AI?'"
