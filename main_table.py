from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from prism.config import MODELS, RUNS_DIR, SPLITS
from prism.metrics import ALL
from prism.scores import Run, baselines, prism, views

BENCHMARKS = ["pope", "cvbench", "vilp", "mmvet"]
LABEL = {"pope": "POPE", "cvbench": "CV-Bench", "vilp": "ViLP", "mmvet": "MM-Vet"}

LAM_MU_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35]
VAUQ_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

OURS = "PRISM"
ORDER = ["Token entropy", "Perplexity", "LN-PE", "VAUQ", OURS]


def _halves(run: Run, split: dict) -> tuple[np.ndarray, np.ndarray] | None:
    pos = {s: i for i, s in enumerate(run.sample_id)}
    tune = np.array(sorted(pos[i] for i in split["tune"] if i in pos), dtype=int)
    ev = np.array(sorted(pos[i] for i in split["eval"] if i in pos), dtype=int)
    if len(ev) < 30 or len(tune) < 10:
        return None
    return tune, ev


def cell_scores(run: Run, tune: np.ndarray, ev: np.ndarray) -> dict[str, np.ndarray]:
    v = views(run)
    wt = run.wrong[tune]

    best, arg = -np.inf, (0.20, 0.35)
    for lam in LAM_MU_GRID:
        for mu in LAM_MU_GRID:
            a = ALL["auroc"](prism(v, lam, mu, tune), wt)
            if np.isfinite(a) and a > best:
                best, arg = a, (lam, mu)

    vauq_best, vauq_arg = -np.inf, 0.5
    for alpha in VAUQ_ALPHAS:
        a = ALL["auroc"]((v["A"] - alpha * v["IS"])[tune], wt)
        if np.isfinite(a) and a > vauq_best:
            vauq_best, vauq_arg = a, alpha

    out = {k: s[ev] for k, s in baselines(run, v).items()}
    out["VAUQ"] = (v["A"] - vauq_arg * v["IS"])[ev]
    out[OURS] = prism(v, arg[0], arg[1], ev)
    return out, arg, vauq_arg


def compute(models: list[str]) -> pd.DataFrame:
    splits = json.loads(SPLITS.read_text())
    rows = []
    for model in models:
        for dataset in BENCHMARKS:
            d = RUNS_DIR / f"{dataset}_{model}"
            if not (d / "features.jsonl").exists() or not (d / "labels.jsonl").exists():
                continue
            run = Run(d)
            halves = _halves(run, splits[dataset])
            if halves is None:
                print(f"  !! {dataset}/{model}: split too small, skipped")
                continue
            tune, ev = halves
            scores, (lam, mu), alpha = cell_scores(run, tune, ev)
            wrong = run.wrong[ev]
            for name, s in scores.items():
                rows.append(dict(dataset=dataset, model=model, method=name,
                                 n=len(ev), lam=lam, mu=mu, vauq_alpha=alpha,
                                 err=100 * float(wrong.mean()),
                                 **{m: 100 * fn(s, wrong) for m, fn in ALL.items()}))
            print(f"  {dataset:<10}{model:<18}n_tune={len(tune):<5}n_eval={len(ev):<5}"
                  f"(lam,mu)=({lam},{mu})")
    return pd.DataFrame(rows)


def report(df: pd.DataFrame) -> None:
    methods = [m for m in ORDER if m in set(df.method)]
    cells = df.groupby(["dataset", "model"]).ngroups

    print(f"\n=== AUROC by benchmark ({cells} cells) ===")
    piv = df.pivot_table(index="method", columns="dataset", values="auroc")
    piv = piv.reindex(index=methods, columns=[b for b in BENCHMARKS if b in piv.columns])
    piv.columns = [LABEL[c] for c in piv.columns]
    piv["Average"] = df.pivot_table(index="method", values="auroc").reindex(methods)
    print(piv.round(2).to_string())

    print("\n=== AUROC by model ===")
    print(df.pivot_table(index="method", columns="model", values="auroc")
          .reindex(methods).round(2).to_string())

    print("\n=== all cells pooled ===")
    print(df.pivot_table(index="method", values=list(ALL))
          .reindex(methods)[list(ALL)].round(2).to_string())

    print(f"\n=== {OURS} minus baseline, paired over cells ===")
    a = df[df.method == OURS].set_index(["dataset", "model"])
    for other in methods:
        if other == OURS:
            continue
        b = df[df.method == other].set_index(["dataset", "model"])
        for metric in ("auroc", "tpr10"):
            d = (a[metric] - b[metric]).dropna()
            if d.empty:
                continue
            p = float(wilcoxon(d).pvalue) if len(d) > 5 and d.abs().sum() > 0 else float("nan")
            print(f"  {metric:>6} vs {other:<15} d {d.mean():+6.2f}  "
                  f"won {int((d > 0).sum())}/{len(d)}  p {p:.3g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    df = compute(args.models)
    if df.empty:
        raise SystemExit("no finished runs found under " + str(RUNS_DIR))
    df.to_csv(args.out, index=False)
    report(df)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
