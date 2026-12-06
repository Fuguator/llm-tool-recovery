#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/3] Ensuring Localagentbench v0.1 is cloned..."
if [ ! -d "vendor/Localagentbench" ]; then
    mkdir -p vendor
    git clone --depth 1 https://github.com/localagentbench/Localagentbench.git vendor/Localagentbench
else
    echo "      vendor/Localagentbench already exists."
fi

echo "[2/3] Creating virtual environment and installing dependencies with uv..."
uv sync --extra dev

echo "[3/3] Done! Next steps:"
echo "      1. Install Ollama (macOS: brew install ollama | Windows: winget install Ollama.Ollama)"
echo "      2. Pull models: bash scripts/pull_models.sh"
echo "      3. Verify setup: uv run python scripts/preflight_check.py"
