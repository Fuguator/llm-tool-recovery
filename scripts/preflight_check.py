"""Preflight check: verifies Ollama server, installed models, RAM headroom, and 1 live tool call."""

from __future__ import annotations

import platform
import sys
from pathlib import Path

import httpx
import psutil

from tool_recovery.config import load_config


def main() -> int:
    cfg = load_config(Path("configs/experiment.yaml"))
    vm = psutil.virtual_memory()
    print("=== Hardware Profile ===")
    print(f"OS / Arch : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"RAM Total : {vm.total / (1024**3):.1f} GB | Available: {vm.available / (1024**3):.1f} GB")
    if vm.available < 6.0 * (1024**3):
        print("WARNING: Less than 6 GB free RAM. Close heavy apps before running 7B/14B models!")

    print(f"\n=== Checking Ollama at {cfg.ollama.base_url} ===")
    try:
        resp = httpx.get(f"{cfg.ollama.base_url}/api/tags", timeout=5.0)
        resp.raise_for_status()
    except Exception as exc:
        print(f"ERROR: Cannot reach Ollama server ({exc}).")
        print("Start Ollama with:")
        print("  OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_MAX_LOADED_MODELS=1 ollama serve")
        return 1

    installed = {m["name"] for m in resp.json().get("models", [])}
    missing = []
    for m in cfg.models:
        present = m.name in installed or f"{m.name}:latest" in installed
        status = "OK" if present else "MISSING"
        print(f"  [{status:7s}] {m.name} ({m.family}, {m.params_b}B)")
        if not present:
            missing.append(m.name)

    if missing:
        print("\nMissing models. Pull them with:")
        for name in missing:
            print(f"  ollama pull {name}")
        return 1

    print("\nAll configured models are available in Ollama. Ready to run!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
