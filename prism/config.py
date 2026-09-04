from __future__ import annotations

import os
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("PRISM_HOME", Path(__file__).resolve().parents[1]))
RUNS_DIR = ROOT / "runs"
IMAGE_DIR = ROOT / "data"
SPLITS = Path(__file__).resolve().parents[1] / "splits.json"

MODELS: dict[str, str] = {
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen2.5-vl-32b": "Qwen/Qwen2.5-VL-32B-Instruct",
    "internvl3-8b": "OpenGVLab/InternVL3-8B-hf",
    "internvl3-14b": "OpenGVLab/InternVL3-14B-hf",
    "internvl3-38b": "OpenGVLab/InternVL3-38B-hf",
    "llava-7b": "llava-hf/llava-1.5-7b-hf",
    "llava-13b": "llava-hf/llava-1.5-13b-hf",
}

JUDGE_ID = "Qwen/Qwen2.5-14B-Instruct"


@dataclass
class ModelConfig:
    name: str = "qwen2.5-vl-7b"
    hf_id: str | None = None
    dtype: str = "auto"
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.8
    enforce_eager: bool = True
    max_num_seqs: int = 64
    trust_remote_code: bool = True

    def resolve(self) -> str:
        return self.hf_id or MODELS.get(self.name, self.name)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 64
    seed: int = 0
    n_samples: int = 10
    sample_temperature: float = 1.0


@dataclass
class ScoreConfig:
    topk_logprobs: int = 20
    neutral_reference: str = "blank"
    lam: float = 0.20
    mu: float = 0.35


@dataclass
class EvalConfig:
    judge_gpu_memory_utilization: float = 0.8
    judge_max_model_len: int = 2048


@dataclass
class Config:
    dataset: str = "pope"
    n_samples: int | None = None
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_name(self) -> str:
        return f"{self.dataset}_{self.model.name}"

    @property
    def run_dir(self) -> Path:
        d = RUNS_DIR / self.run_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def load(path: str | Path) -> "Config":
        with open(path) as f:
            return _from_dict(Config, yaml.safe_load(f) or {})

    def dump(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(_to_dict(self), f, sort_keys=False)


def _from_dict(cls: type, d: dict) -> Any:
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        sub = f.default_factory() if f.default_factory is not MISSING else f.default
        kwargs[f.name] = _from_dict(type(sub), v) if isinstance(v, dict) and is_dataclass(sub) else v
    return cls(**kwargs)


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    return obj


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    for ov in overrides:
        key, val = ov.split("=", 1)
        obj = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            obj = getattr(obj, p)
        setattr(obj, parts[-1], _coerce(val, getattr(obj, parts[-1], None)))
    return cfg


def _coerce(val: str, like: Any) -> Any:
    if val.lower() in ("none", "null"):
        return None
    if isinstance(like, bool):
        return val.lower() in ("1", "true", "yes")
    if isinstance(like, int) and not isinstance(like, bool):
        return int(val)
    if isinstance(like, float):
        return float(val)
    if like is None:
        for cast in (int, float):
            try:
                return cast(val)
            except ValueError:
                pass
    return val
