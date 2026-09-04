from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np
from PIL import Image

from .backend import ScoreRequest, VLLMBackend, js_divergence
from .config import Config
from .data import load_dataset
from .labels import RULE_BASED, label_rule_based, label_with_judge
from .metrics import ALL
from .prompts import build_prompt, format_question
from .scores import Run, baselines, prism, views

GREY = (128, 128, 128)


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _read(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def _images(samples, ids=None):
    want = None if ids is None else set(ids)
    out = {}
    for s in samples:
        if want is not None and s["sample_id"] not in want:
            continue
        try:
            out[s["sample_id"]] = Image.open(s["image_path"]).convert("RGB")
        except Exception:
            pass
    return out


def stage_generate(cfg: Config):
    out_dir = cfg.run_dir
    cfg.dump(out_dir / "config.yaml")
    samples = load_dataset(cfg.dataset, cfg.n_samples, cfg.seed)
    backend = VLLMBackend(cfg.model, cfg.score.topk_logprobs)
    processor = backend.get_processor()
    images = _images(samples)

    prompts, metas = [], []
    for s in samples:
        img = images.get(s["sample_id"])
        if img is None:
            continue
        text = build_prompt(processor, format_question(s))
        prompts.append((text, img))
        metas.append((s, text))

    t0 = time.time()
    outs = backend.generate(prompts, cfg.generation.max_new_tokens,
                            temperature=0.0, seed=cfg.generation.seed)
    records = []
    for (s, text), cands in zip(metas, outs):
        answer_text, ids = cands[0]
        records.append({"sample_id": s["sample_id"], "dataset": s["dataset"],
                        "split": s["split"], "question": s["question"],
                        "answers": s["answers"], "image_path": s["image_path"],
                        "prompt_text": text,
                        "prompt_token_ids": backend.tokenize(text),
                        "answer_text": answer_text, "answer_token_ids": list(ids)})
    _write(out_dir / "generations.jsonl", records)
    backend.shutdown()
    print(f"[generate] {len(records)} answers in {time.time() - t0:.0f}s")


def stage_score(cfg: Config, chunk: int = 256):
    out_dir = cfg.run_dir
    records = _read(out_dir / "generations.jsonl")
    images = _images(load_dataset(cfg.dataset, cfg.n_samples, cfg.seed),
                     [r["sample_id"] for r in records])
    backend = VLLMBackend(cfg.model, cfg.score.topk_logprobs)
    topk = cfg.score.topk_logprobs

    t0, feats = time.time(), []
    for start in range(0, len(records), chunk):
        batch = records[start:start + chunk]
        reqs = []
        for r in batch:
            img = images.get(r["sample_id"])
            if img is None or not r["answer_token_ids"]:
                continue
            ref = Image.new("RGB", img.size, GREY)
            reqs.append(ScoreRequest(f"{r['sample_id']}|full", r["prompt_token_ids"],
                                     r["answer_token_ids"], img))
            reqs.append(ScoreRequest(f"{r['sample_id']}|txt", r["prompt_token_ids"],
                                     r["answer_token_ids"], ref))
        got = defaultdict(dict)
        for res in backend.score(reqs, topk=topk):
            sid, ch = res.key.split("|")
            got[sid][ch] = res

        for r in batch:
            pair = got.get(r["sample_id"], {})
            if "full" not in pair or "txt" not in pair:
                continue
            full, txt = pair["full"], pair["txt"]
            n = min(len(full.logprobs), len(txt.logprobs))
            if n == 0:
                continue
            lev = [js_divergence(full.topk[i], txt.topk[i], backend.vocab_size)
                   for i in range(n)] if full.topk and txt.topk else [0.0] * n
            feats.append({"sample_id": r["sample_id"],
                          "lp_full": full.logprobs[:n], "lp_txt": txt.logprobs[:n],
                          "H_full": full.entropies[:n], "H_txt": txt.entropies[:n],
                          "lev": lev})
        print(f"[score] {min(start + chunk, len(records))}/{len(records)}", flush=True)

    _write(out_dir / "features.jsonl", feats)
    backend.shutdown()
    dt = time.time() - t0
    print(f"[score] {len(feats)} samples in {dt:.0f}s ({dt / max(1, len(feats)) * 1e3:.0f} ms/sample)")


def stage_sample(cfg: Config, chunk: int = 128):
    out_dir = cfg.run_dir
    records = _read(out_dir / "generations.jsonl")
    images = _images(load_dataset(cfg.dataset, cfg.n_samples, cfg.seed),
                     [r["sample_id"] for r in records])
    backend = VLLMBackend(cfg.model, topk_logprobs=0)
    k = cfg.generation.n_samples

    rows = []
    for start in range(0, len(records), chunk):
        batch = records[start:start + chunk]
        outs = backend.generate([(r["prompt_text"], images.get(r["sample_id"]))
                                 for r in batch],
                                cfg.generation.max_new_tokens,
                                temperature=cfg.generation.sample_temperature,
                                n=k, seed=cfg.seed)
        reqs = [ScoreRequest(f"{r['sample_id']}|{j}", r["prompt_token_ids"], list(ids),
                             images.get(r["sample_id"]))
                for r, cands in zip(batch, outs)
                for j, (_t, ids) in enumerate(cands) if ids]
        scored = {s.key: s for s in backend.score(reqs, topk=0)}
        for r, cands in zip(batch, outs):
            nll = []
            for j, (_t, ids) in enumerate(cands):
                s = scored.get(f"{r['sample_id']}|{j}")
                if s and s.logprobs:
                    nll.append([-float(x) for x in s.logprobs])
            rows.append({"sample_id": r["sample_id"], "token_nll": nll})
        print(f"[sample] {min(start + chunk, len(records))}/{len(records)}", flush=True)

    _write(out_dir / "samples.jsonl", rows)
    backend.shutdown()


def stage_label(cfg: Config):
    out_dir = cfg.run_dir
    records = _read(out_dir / "generations.jsonl")
    if cfg.dataset in RULE_BASED:
        labels = label_rule_based(records)
    else:
        labels = label_with_judge(records, cfg.eval.judge_gpu_memory_utilization,
                                  cfg.eval.judge_max_model_len)
    _write(out_dir / "labels.jsonl", labels)
    acc = float(np.mean([l["correct"] for l in labels])) if labels else float("nan")
    print(f"[label] {len(labels)} labels, accuracy={acc:.3f}")


def stage_evaluate(cfg: Config):
    run = Run(cfg.run_dir)
    v = views(run)
    scores = {"PRISM": prism(v, cfg.score.lam, cfg.score.mu), **baselines(run, v)}
    print(f"\n=== {cfg.dataset} / {cfg.model.name}  (n={run.n}, "
          f"error rate={run.wrong.mean():.3f}) ===")
    print(f"{'method':<16}" + "".join(f"{m:>10}" for m in ALL))
    out = {}
    for name, s in scores.items():
        out[name] = {m: 100 * fn(s, run.wrong) for m, fn in ALL.items()}
        print(f"{name:<16}" + "".join(f"{out[name][m]:>10.2f}" for m in ALL))
    (cfg.run_dir / "metrics.json").write_text(json.dumps(out, indent=2))
