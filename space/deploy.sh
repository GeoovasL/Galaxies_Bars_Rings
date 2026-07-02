#!/usr/bin/env bash
# Deploy this folder as a Hugging Face Space (Gradio).
#
# A Space RUNS the app; a model repo only STORES files. For the live Legacy
# Survey demo you need a Space, so every command below uses --repo-type space.
#
# Run from the repo root:  bash space/deploy.sh
set -euo pipefail

REPO="ProyectoIntegrador39/proyecto-integrador"
WEIGHTS="outputs/zoobot_base_natural.pt"

# 1. Log in (opens a browser / asks for a token with write scope).
hf auth whoami >/dev/null 2>&1 || hf auth login

# 2. Create the Space (skip if it already exists).
hf repo create "$REPO" --repo-type space --space_sdk gradio -y || true

# 3. Put the checkpoint next to the app so it ships with the Space (Git LFS).
cp "$WEIGHTS" space/zoobot_base_natural.pt

# 4. Upload the Space contents (app.py, galaxy_ellipse.py, requirements.txt,
#    README.md and the checkpoint) to the repo root.
hf upload "$REPO" ./space . --repo-type space

echo "Listo. Abrí: https://huggingface.co/spaces/$REPO"
