# Multi-Step Tool-Calling Reliability & Schema-Guided Error Recovery in Compact Open-Weight LLMs

Reproducible experimental harness for evaluating multi-step tool-calling reliability (85 tasks from **Local Agent Bench v0.1**, 10 deterministic MCP mock tools) and three recovery strategies (`S0`, `S1`, `S2`) in compact local LLMs (3B–14B, Ollama, `Q4_K_M`, `temperature=0`).

## Quick Start

### 1. Environment Setup (macOS / Windows)
```bash
bash scripts/setup_env.sh
```
*(On Windows in PowerShell: run `uv sync --extra dev` and clone `https://github.com/localagentbench/Localagentbench.git` into `vendor/Localagentbench`.)*

### 2. Install Ollama and Pull 5 Models (~22.5 GB)
```bash
# macOS:
brew install ollama
# Windows:
# winget install Ollama.Ollama

# Start the Ollama server with KV-cache memory savings (especially important for M1 Pro 16 GB and RTX 3060 6 GB):
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_MAX_LOADED_MODELS=1 ollama serve

# In another terminal — pull the 5 models:
bash scripts/pull_models.sh

# Preflight check:
uv run python scripts/preflight_check.py
```

### 3. Smoke Test (5 Tasks, Fastest Model)
```bash
uv run tr-run --models llama3.2:3b --strategies S0 S1 S2 --limit 5
```

### 4. Full Run (Short Per-Model Sessions with Checkpoint/Resume and Cooldowns)
```bash
# Example safe run with a 1.5s cooldown between tasks (can be interrupted with Ctrl+C and resumed later):
uv run tr-run --models llama3.2:3b --cooldown-s 1.5
uv run tr-run --models qwen2.5:3b --cooldown-s 1.5
uv run tr-run --models qwen2.5:7b --cooldown-s 1.5
uv run tr-run --models mistral:7b --cooldown-s 1.5
uv run tr-run --models qwen2.5:14b --cooldown-s 2.0
```
> **Important for RQ3:** To keep `p50/p95` latency and `tok/s` metrics scientifically comparable, run all 5 models on the same machine/GPU.

### 5. Analysis, `F1–F6` Taxonomy, and 4 Figures (300 DPI)
```bash
uv run tr-analyze
uv run tr-plot
```
Results are saved to `data/` (`summary_metrics.csv`, `failure_distribution.csv`, `statistical_tests.csv`, `manual_validation_sheet.csv`) and `figures/` (4 figures in 300 DPI `.png` and `.pdf`).
