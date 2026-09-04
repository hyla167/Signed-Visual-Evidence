from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field

import numpy as np
from PIL.Image import Image

MAX_PIXELS = 1280 * 28 * 28


@dataclass
class ScoreRequest:
    key: str
    prompt_token_ids: list[int]
    answer_token_ids: list[int]
    image: Image | None = None


@dataclass
class ScoreResult:
    key: str
    logprobs: list[float] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    topk: list[dict[int, float]] = field(default_factory=list)


def truncated_entropy(d: dict[int, float], vocab: int) -> float:
    if not d:
        return 0.0
    lp = np.fromiter(d.values(), dtype=np.float64, count=len(d))
    p = np.exp(lp)
    h = float(-(p * lp).sum())
    m = 1.0 - float(min(1.0, p.sum()))
    if m > 1e-9:
        h += m * math.log(max(1, vocab - len(d)) / m)
    return h


def js_divergence(d1: dict[int, float], d2: dict[int, float], vocab: int) -> float:
    if not d1 or not d2:
        return 0.0
    union = set(d1) | set(d2)
    m1 = max(1e-12, 1.0 - min(1.0, sum(math.exp(v) for v in d1.values())))
    m2 = max(1e-12, 1.0 - min(1.0, sum(math.exp(v) for v in d2.values())))
    t1, t2 = m1 / max(1, vocab - len(d1)), m2 / max(1, vocab - len(d2))
    js = 0.0
    for t in union:
        p = math.exp(d1[t]) if t in d1 else t1
        q = math.exp(d2[t]) if t in d2 else t2
        mid = 0.5 * (p + q)
        js += 0.5 * p * math.log(p / mid) + 0.5 * q * math.log(q / mid)
    n_out = max(0, vocab - len(union))
    if n_out:
        mid = 0.5 * (t1 + t2)
        js += n_out * (0.5 * t1 * math.log(t1 / mid) + 0.5 * t2 * math.log(t2 / mid))
    return float(max(0.0, js))


def _untied_lm_head(hf_id: str, trust_remote_code: bool) -> dict:
    """InternVL3-*-hf declares tied embeddings but ships a distinct lm_head;
    vLLM honours the config and emits garbage unless this is overridden."""
    try:
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
        tied = getattr(cfg, "tie_word_embeddings", None)
        if tied is None:
            tied = getattr(getattr(cfg, "text_config", None), "tie_word_embeddings", False)
        if not tied:
            return {}
        try:
            idx = hf_hub_download(hf_id, "model.safetensors.index.json")
            keys = list(json.loads(open(idx).read()).get("weight_map", {}))
        except Exception:
            path = hf_hub_download(hf_id, "model.safetensors")
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                keys = list(json.loads(f.read(n).decode()).keys())
        if any(k.endswith("lm_head.weight") for k in keys):
            return {"tie_word_embeddings": False}
    except Exception:
        pass
    return {}


def _max_model_len(hf_id: str, requested: int, trust_remote_code: bool) -> int:
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
        tc = getattr(cfg, "text_config", cfg)
        limit = getattr(tc, "max_position_embeddings", None) or \
            getattr(cfg, "max_position_embeddings", None)
        if limit:
            return min(requested, int(limit))
    except Exception:
        pass
    return requested


class VLLMBackend:
    def __init__(self, cfg, topk_logprobs: int = 20):
        from vllm import LLM

        self.cfg = cfg
        hf_id = cfg.resolve()
        overrides = _untied_lm_head(hf_id, cfg.trust_remote_code)
        mm_kwargs = ({"max_pixels": MAX_PIXELS}
                     if "qwen" in hf_id.lower() and "-vl" in hf_id.lower() else {})
        self.max_len = _max_model_len(hf_id, cfg.max_model_len, cfg.trust_remote_code)

        self.llm = LLM(
            model=hf_id, dtype=cfg.dtype, max_model_len=self.max_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enforce_eager=cfg.enforce_eager, max_num_seqs=cfg.max_num_seqs,
            limit_mm_per_prompt={"image": 1}, trust_remote_code=cfg.trust_remote_code,
            disable_log_stats=True, max_logprobs=max(1, int(topk_logprobs)) + 1,
            **({"hf_overrides": overrides} if overrides else {}),
            **({"mm_processor_kwargs": mm_kwargs} if mm_kwargs else {}),
        )
        self.tok = self.llm.get_tokenizer()
        try:
            self.vocab_size = int(
                self.llm.llm_engine.vllm_config.model_config.get_vocab_size())
        except Exception:
            self.vocab_size = len(self.tok)

    def get_processor(self):
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(
            self.cfg.resolve(), trust_remote_code=self.cfg.trust_remote_code)

    def tokenize(self, text: str) -> list[int]:
        return list(self.tok(text).input_ids)

    @staticmethod
    def _mm(image):
        return {"multi_modal_data": {"image": image}} if image is not None else {}

    def generate(self, prompts, max_new_tokens: int, temperature: float = 0.0,
                 n: int = 1, seed: int = 0):
        from vllm import SamplingParams

        sp = SamplingParams(temperature=temperature,
                            top_p=1.0 if temperature == 0 else 0.95,
                            max_tokens=max_new_tokens, n=n,
                            seed=seed if temperature > 0 else None)
        req = [{"prompt": text, **self._mm(img)} for text, img in prompts]
        return [[(c.text, list(c.token_ids)) for c in o.outputs]
                for o in self.llm.generate(req, sp)]

    def score(self, reqs: list[ScoreRequest], topk: int = 20) -> list[ScoreResult]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        if not reqs:
            return []
        sp = SamplingParams(temperature=0.0, max_tokens=1,
                            prompt_logprobs=int(topk) if topk > 0 else 0)
        prompts, keep = [], []
        for i, r in enumerate(reqs):
            if not r.answer_token_ids:
                continue
            ids = list(r.prompt_token_ids) + list(r.answer_token_ids)
            if len(ids) > self.max_len - 8:
                over = len(ids) - (self.max_len - 8)
                ids = list(r.prompt_token_ids)[over:] + list(r.answer_token_ids)
            prompts.append(TokensPrompt(prompt_token_ids=ids, **self._mm(r.image)))
            keep.append(i)

        outs = self.llm.generate(prompts, sp)
        by_idx: dict[int, ScoreResult] = {}
        for out, i in zip(outs, keep):
            r = reqs[i]
            n_ans = len(r.answer_token_ids)
            # prompt_token_ids must stay unexpanded (one image placeholder); a
            # pre-expanded prompt or a re-tokenised string silently misaligns here.
            assert list(out.prompt_token_ids)[-n_ans:] == list(r.answer_token_ids), \
                f"teacher-forcing misalignment for {r.key!r}"
            lps, ents, tk = [], [], []
            for pos, tid in zip(out.prompt_logprobs[-n_ans:], r.answer_token_ids):
                if pos is None:
                    lps.append(0.0); ents.append(0.0); tk.append({})
                    continue
                e = pos[tid]
                lps.append(float(e.logprob if hasattr(e, "logprob") else e))
                if topk > 0:
                    d = {int(k): float(v.logprob if hasattr(v, "logprob") else v)
                         for k, v in pos.items()}
                    tk.append(d)
                    ents.append(truncated_entropy(d, self.vocab_size))
            by_idx[i] = ScoreResult(r.key, lps, ents, tk)
        return [by_idx.get(i, ScoreResult(r.key)) for i, r in enumerate(reqs)]

    def shutdown(self):
        try:
            del self.llm
        except Exception:
            pass
