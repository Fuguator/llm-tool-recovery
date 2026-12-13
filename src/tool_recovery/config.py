"""Pydantic configuration loader for experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


StrategyName = Literal["S0", "S1", "S2"]


class ExperimentSettings(BaseModel):
    name: str = "compact-llm-tool-recovery-v1"
    seed: int = 42
    categories: list[str] = Field(default_factory=lambda: ["json", "tool", "multistep", "recovery"])
    max_steps_per_task: int = 10
    cooldown_s: float = 1.0
    pause_every_n: int = 25
    pause_duration_s: float = 10.0


class OllamaOptions(BaseModel):
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192
    num_predict: int = 1024


class OllamaSettings(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    timeout_s: float = 180.0
    keep_alive: str = "10m"
    options: OllamaOptions = Field(default_factory=OllamaOptions)


class StrategySettings(BaseModel):
    label: str
    max_retries: int = 0


class ModelSpec(BaseModel):
    name: str
    family: str
    params_b: float
    quantization: str = "Q4_K_M"
    think: bool | None = None

    @property
    def slug(self) -> str:
        return self.name.replace(":", "_").replace("/", "_")


class PathsSettings(BaseModel):
    localagentbench_dir: Path = Path("vendor/Localagentbench")
    runs_dir: Path = Path("runs")
    data_dir: Path = Path("data")
    figures_dir: Path = Path("figures")


class RootConfig(BaseModel):
    experiment: ExperimentSettings = Field(default_factory=ExperimentSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    strategies: dict[StrategyName, StrategySettings]
    models: list[ModelSpec]
    paths: PathsSettings = Field(default_factory=PathsSettings)


def load_config(path: Path | str = "configs/experiment.yaml") -> RootConfig:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return RootConfig.model_validate(raw)
