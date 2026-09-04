from __future__ import annotations

import json
from pathlib import Path

import numpy as np

EPS = 1e-12


class Run:
    def __init__(self, run_dir: str | Path):
        run_dir = Path(run_dir)
        labels, splits = {}, {}
        for line in (run_dir / "labels.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                labels[r["sample_id"]] = int(r["correct"])
                splits[r["sample_id"]] = r.get("split", "default")

        ids, lens, cols = [], [], {k: [] for k in ("lp_full", "lp_txt", "H_full", "H_txt", "lev")}
        for line in (run_dir / "features.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["sample_id"] not in labels or not r["lp_full"]:
                continue
            ids.append(r["sample_id"])
            lens.append(len(r["lp_full"]))
            for k in cols:
                cols[k].append(np.asarray(r[k], dtype=np.float64))

        self.dir = run_dir
        self.sample_id = np.asarray(ids)
        self.ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        self.lens = np.maximum(np.diff(self.ptr), 1)
        self.n = len(ids)
        self.wrong = np.array([1 - labels[i] for i in ids], dtype=np.int8)
        self.split = np.array([splits[i] for i in ids])
        for k, v in cols.items():
            setattr(self, k, np.concatenate(v) if v else np.zeros(0))

    def seg_sum(self, x: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(x)])
        return c[self.ptr[1:]] - c[self.ptr[:-1]]

    def wmean(self, x: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        uni = self.seg_sum(x) / self.lens
        if w is None:
            return uni
        w = np.maximum(w, 0.0)
        tot = self.seg_sum(w)
        return np.where(tot > 1e-8, self.seg_sum(w * x) / np.maximum(tot, EPS), uni)

    @property
    def g_V(self) -> np.ndarray:
        return self.lp_full - self.lp_txt

    def ln_pe(self) -> np.ndarray | None:
        path = self.dir / "samples.jsonl"
        if not path.exists():
            return None
        by_id = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            vals = [float(np.mean(t)) for t in r["token_nll"] if len(t)]
            if vals:
                by_id[r["sample_id"]] = float(np.mean(vals))
        out = np.array([by_id.get(s, np.nan) for s in self.sample_id], float)
        if not np.isfinite(out).any():
            return None
        return np.where(np.isfinite(out), out, np.nanmedian(out))


def rk(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        fill = np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0
        x = np.where(np.isfinite(x), x, fill)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv] / len(x)


def views(run: Run) -> dict[str, np.ndarray]:
    gV = run.g_V
    return {
        "U_sum": run.seg_sum(run.H_full),
        "C": run.seg_sum(np.maximum(-gV, 0.0)) / np.maximum(run.seg_sum(np.abs(gV)), EPS),
        "U_lev": run.wmean(run.H_full, run.lev),
        "A": run.wmean(run.H_full),
        "IS": run.wmean(run.H_txt - run.H_full),
    }


def prism(v: dict[str, np.ndarray], lam: float = 0.20, mu: float = 0.35,
          idx: np.ndarray | None = None) -> np.ndarray:
    cut = (lambda x: x) if idx is None else (lambda x: x[idx])
    return (rk(cut(v["U_sum"])) + lam * rk(cut(v["C"])) + mu * rk(cut(v["U_lev"])))


def baselines(run: Run, v: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {
        "Token entropy": v["A"],
        "Perplexity": np.exp(-run.seg_sum(run.lp_full) / run.lens),
        "VAUQ": v["A"] - 0.5 * v["IS"],
    }
    lnpe = run.ln_pe()
    if lnpe is not None:
        out["LN-PE"] = lnpe
    return out
