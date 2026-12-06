#!/usr/bin/env bash
set -euo pipefail

# Recommended Ollama settings for M1 Pro 16GB (and RTX 3060 6GB):
# Run Ollama server with:
#   OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_MAX_LOADED_MODELS=1 ollama serve

MODELS=(
    "llama3.2:3b"
    "qwen2.5:3b"
    "qwen2.5:7b"
    "mistral:7b"
    "qwen2.5:14b"
)

if ! command -v ollama >/dev/null 2>&1; then
    echo "ERROR: 'ollama' not found in PATH."
    echo "Install it first:"
    echo "  macOS:   brew install ollama"
    echo "  Windows: winget install Ollama.Ollama"
    exit 1
fi

for model in "${MODELS[@]}"; do
    echo "=== Pulling ${model} ==="
    ollama pull "$model"
done

echo ""
echo "=== Verifying installed models ==="
ollama list
