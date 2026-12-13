# Multi-Step Tool-Calling Reliability & Schema-Guided Error Recovery in Compact Open-Weight LLMs

Reproducible Google Colab (**Tesla T4, 15 GB VRAM**) experimental harness for evaluating multi-step tool-calling reliability on **85 tasks** from **Local Agent Bench v0.1** (10 deterministic MCP mock tools across `json`, `tool`, `multistep`, and `recovery` categories), comparing **3 training-free recovery strategies** across **7 compact open-weight LLMs** (`Q4_K_M`, `temperature=0`, `seed=42`, `num_ctx=8192`, `num_predict=1024`, **1,785 trajectories** total).

## Recovery Strategies

| Strategy | Label | Description |
| :--- | :--- | :--- |
| **`S0`** | Baseline | Standard execution (`max_retries: 0`) |
| **`S1`** | Blind Retry ($k \le 2$) | Bounded retry on validation/tool errors without schema diagnostics |
| **`S2`** | Schema-Guided Diagnostic Retry ($k \le 2$) | Bounded retry with deterministic JSON Schema / signature diagnostic feedback |

## Evaluated Models (`configs/colab.yaml`)

| Model Tag (Ollama) | Family | Params | Quantization | `think` |
| :--- | :--- | :---: | :---: | :---: |
| `llama3.2:3b` | Llama-3.2 | 3.2B | `Q4_K_M` | — |
| `qwen2.5:3b` | Qwen-2.5 | 3.1B | `Q4_K_M` | — |
| `qwen2.5:7b` | Qwen-2.5 | 7.6B | `Q4_K_M` | — |
| `llama3.1:8b` | Llama-3.1 | 8.0B | `Q4_K_M` | — |
| `qwen3.5:9b` | Qwen-3.5 | 9.0B | `Q4_K_M` | `false` |
| `gemma4:12b` | Gemma-4 | 12.0B | `Q4_K_M` | `false` |
| `qwen2.5:14b` | Qwen-2.5 | 14.8B | `Q4_K_M` | — |

> **Why `think: false`?** On `qwen3.5:9b` and `gemma4:12b`, built-in reasoning mode is explicitly disabled so external recovery (`S1`/`S2`) is isolated from internal `<think>` tokens and `RQ3` latency/token metrics stay comparable across all 7 models.

## Running in Google Colab (Tesla T4)

Open [`colab_runner.ipynb`](colab_runner.ipynb) in Google Colab, select a **T4 GPU** runtime, and execute cells 1–7 in order:

1. **Cell 1 — Google Drive + GPU/Python Check:** Mounts Google Drive, creates `/content/drive/MyDrive/tool_recovery_t4_v3`, and prints Python, GPU, and disk info.
2. **Cell 2 — Project Code + Benchmark + Dependencies:** Clones `https://github.com/Fuguator/llm-tool-recovery.git` into `/content/project`, clones `vendor/Localagentbench`, installs `pip install -e ".[dev]"`, and runs `pytest -q`.  
   *Note: The repository must be **Public**, or you must supply a GitHub PAT in `REPO_URL` for `git clone` to succeed.*
3. **Cell 3 — Ollama Server (T4 15 GB):** Installs Ollama and starts `ollama serve` with `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_MAX_LOADED_MODELS=1`, and `OLLAMA_NUM_PARALLEL=1`.
4. **Cell 4 — T4 Smoke Test:** Pulls and runs short slices of `llama3.2:3b`, `llama3.1:8b`, `qwen3.5:9b`, `gemma4:12b`, and `qwen2.5:14b`, verifies native `tool_calls` and `100% GPU` placement (`ollama ps`), and checks `tr-analyze` and `tr-plot` in `/tmp/tr_smoke`.
5. **Cells 5–6 — Main Runs:** Defines `run_model(model, require_t4=True, cleanup=True)` and runs all 7 models one by one. Each call enforces a **Tesla T4** GPU (for `RQ3` comparability), appends to `gpu_log.txt`, writes/resumes traces directly on Google Drive, prints `S0/S1/S2` line counts (`n/85`), and cleans up the Ollama model from disk afterwards.
6. **Cell 7 — Completeness Check + Analysis + 4 Figures:** Verifies `21/21` JSONL files (`1,785/1785` traces), runs `tr-analyze --config configs/colab.yaml --audit-sample 50` and `tr-plot --config configs/colab.yaml`, and displays the 4 generated figures.

## Outputs (Google Drive)

All experiment artifacts are saved under `/content/drive/MyDrive/tool_recovery_t4_v3/`:

- `runs/<model_slug>/{S0,S1,S2}.jsonl` — 21 trajectory files (1,785 traces total)
- `data/` — `summary_metrics.csv`, `per_task_results.csv`, `failure_distribution.csv` (`F0–F7` failure taxonomy), `statistical_tests.csv`, and `manual_validation_sheet.csv`
- `figures/` — 4 publication figures at 300 DPI (`.png` and `.pdf`)
- `gpu_log.txt` — timestamped GPU verification log per model run

## Repository Structure

- `colab_runner.ipynb` — Google Colab T4 notebook (cells 1–7)
- `configs/colab.yaml` — Colab T4 experiment configuration (`compact-llm-tool-recovery-t4-v3`)
- `src/tool_recovery/` — runner, Ollama client, JSON Schema validator, `S0/S1/S2` recovery strategies, trace logger, `F0–F7` taxonomy, metrics, and plotting
- `tests/` — unit tests (`pytest -q`)
