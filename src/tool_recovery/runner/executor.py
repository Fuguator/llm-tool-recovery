"""CLI experiment runner (tr-run) with checkpoint/resume and thermal cooldown pacing."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from tqdm import tqdm

from tool_recovery.analysis.taxonomy import classify_trace
from tool_recovery.benchmark.loader import load_tasks
from tool_recovery.benchmark.mcp_bridge import MCPToolBridge
from tool_recovery.config import StrategyName, load_config
from tool_recovery.llm.ollama_client import OllamaClient
from tool_recovery.logging.trace_schema import (
    HardwareProfile,
    append_trace,
    load_completed_task_ids,
)
from tool_recovery.recovery.strategies import execute_task


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="tr-run",
        description="Run Local Agent Bench v0.1 under S0/S1/S2 strategies with checkpoint/resume.",
    )
    p.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    p.add_argument("--models", nargs="+", default=None, help="Subset of model names to run (e.g. llama3.2:3b)")
    p.add_argument("--strategies", nargs="+", choices=["S0", "S1", "S2"], default=["S0", "S1", "S2"])
    p.add_argument("--categories", nargs="+", choices=["json", "tool", "multistep", "recovery"], default=None)
    p.add_argument("--limit", type=int, default=None, help="Run at most N tasks per model/strategy (for smoke tests)")
    p.add_argument("--cooldown-s", type=float, default=None, help="Seconds to pause between tasks for thermal safety")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    hardware = HardwareProfile.detect()

    categories = args.categories or cfg.experiment.categories
    tasks = load_tasks(cfg.paths.localagentbench_dir, categories=categories)
    if args.limit is not None:
        tasks = tasks[: args.limit]

    models = cfg.models
    if args.models:
        wanted = set(args.models)
        models = [m for m in cfg.models if m.name in wanted]
        if not models:
            print(f"ERROR: None of {args.models} matched configs/experiment.yaml", file=sys.stderr)
            return 1

    cooldown_s = args.cooldown_s if args.cooldown_s is not None else cfg.experiment.cooldown_s
    bridge = MCPToolBridge(cfg.paths.localagentbench_dir)
    client = OllamaClient(cfg.ollama)

    print(f"Hardware : {hardware.os} {hardware.machine} ({hardware.ram_total_gb} GB RAM)")
    print(f"Models   : {[m.name for m in models]}")
    print(f"Strategy : {args.strategies} | Tasks: {len(tasks)} | Cooldown: {cooldown_s}s")

    try:
        for model_spec in models:
            for strat in args.strategies:
                strategy: StrategyName = strat
                out_path = cfg.paths.runs_dir / model_spec.slug / f"{strategy}.jsonl"
                done_ids = load_completed_task_ids(out_path)
                pending = [t for t in tasks if t.id not in done_ids]

                if not pending:
                    print(f"[SKIP] {model_spec.name} / {strategy}: all {len(tasks)} tasks already completed.")
                    continue

                print(f"\n[RUN] {model_spec.name} / {strategy}: {len(pending)} pending ({len(done_ids)} resumed)")
                bar = tqdm(pending, desc=f"{model_spec.name} [{strategy}]", unit="task")
                for idx, task in enumerate(bar, start=1):
                    trace = execute_task(
                        task=task,
                        model_spec=model_spec,
                        strategy=strategy,
                        client=client,
                        bridge=bridge,
                        config=cfg,
                        hardware=hardware,
                    )
                    trace.auto_failure_codes = classify_trace(trace)
                    append_trace(out_path, trace)
                    bar.set_postfix(passed=trace.passed, tok=trace.total_tokens, tps=trace.mean_tokens_per_sec)

                    if cooldown_s > 0 and idx < len(pending):
                        time.sleep(cooldown_s)
                    if (
                        cfg.experiment.pause_every_n > 0
                        and idx % cfg.experiment.pause_every_n == 0
                        and idx < len(pending)
                    ):
                        time.sleep(cfg.experiment.pause_duration_s)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Progress safely saved in JSONL checkpoints — re-run to resume.")
        return 130
    finally:
        client.close()

    print("\nCompleted requested runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
