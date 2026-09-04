from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .config import IMAGE_DIR

REGISTRY: dict[str, Callable[[], list[dict]]] = {}


def register(name: str):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


def load_dataset(name: str, n: int | None = None, seed: int = 0) -> list[dict]:
    if name not in REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; have {sorted(REGISTRY)}")
    manifest = IMAGE_DIR / name / "samples.jsonl"
    if manifest.exists():
        samples = [json.loads(l) for l in manifest.read_text().splitlines() if l.strip()]
    else:
        samples = REGISTRY[name]()
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("".join(json.dumps(s) + "\n" for s in samples))
    if n is not None and n < len(samples):
        import random
        random.Random(seed).shuffle(samples)
        samples = samples[:n]
    return samples


def _img_dir(name: str) -> Path:
    d = IMAGE_DIR / name / "images"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(img: Any, path: Path) -> str:
    if path.exists():
        return str(path)
    if isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))
    img.convert("RGB").save(path, format="JPEG", quality=95)
    return str(path)


def _hf(*args, **kw):
    from datasets import load_dataset as ld
    return ld(*args, **kw)


def _sample(sid, dataset, question, answers, image_path, split="default", **meta) -> dict:
    return {"sample_id": sid, "dataset": dataset, "question": question,
            "answers": answers, "image_path": image_path, "split": split, **meta}


@register("pope")
def load_pope(max_per_category: int = 1000) -> list[dict]:
    ds = _hf("lmms-lab/POPE", split="test")
    d, counts, out = _img_dir("pope"), {}, []
    for i, row in enumerate(ds):
        cat = str(row.get("category", "default"))
        if counts.get(cat, 0) >= max_per_category:
            continue
        counts[cat] = counts.get(cat, 0) + 1
        sid = f"pope_{i:06d}"
        out.append(_sample(sid, "pope", row["question"], [str(row["answer"])],
                           _save(row["image"], d / f"{sid}.jpg"), cat))
    return out


@register("cvbench")
def load_cvbench() -> list[dict]:
    ds = _hf("nyu-visionx/CV-Bench", split="test")
    d, out = _img_dir("cvbench"), []
    for i, row in enumerate(ds):
        sid = f"cvbench_{i:05d}"
        letter = str(row["answer"]).strip("()").strip()
        choices = list(row["choices"])
        idx = ord(letter) - ord("A") if letter[:1].isalpha() else -1
        gold = [letter] + ([str(choices[idx])] if 0 <= idx < len(choices) else [])
        out.append(_sample(sid, "cvbench", row["question"], gold,
                           _save(row["image"], d / f"{sid}.jpg"),
                           str(row.get("type", "default")), choices=choices))
    return out


@register("vilp")
def load_vilp() -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    table = pq.read_table(hf_hub_download("ViLP/ViLP", "ViLP.parquet",
                                          repo_type="dataset")).to_pylist()
    d, out = _img_dir("vilp"), []
    for qi, row in enumerate(table):
        for k in (1, 2):
            img, ans = row.get(f"image{k}"), row.get(f"answer{k}")
            if img is None or ans is None:
                continue
            sid = f"vilp_{qi:04d}_{k}"
            out.append(_sample(sid, "vilp", row["question"], [str(ans)],
                               _save(img, d / f"{sid}.jpg"),
                               "factual" if k == 1 else "counterfactual"))
    return out


@register("mmvet")
def load_mmvet() -> list[dict]:
    ds = _hf("lmms-lab/MMVet", split="test")
    d, out = _img_dir("mmvet"), []
    for row in ds:
        sid = f"mmvet_{row['question_id']}"
        out.append(_sample(sid, "mmvet", row["question"],
                           str(row["answer"]).split("<OR>"),
                           _save(row["image"], d / f"{sid}.jpg")))
    return out
