from __future__ import annotations

import re
from collections import Counter

from .config import JUDGE_ID

RULE_BASED = {"pope": "yesno", "cvbench": "mcq"}

JUDGE_PROMPT = ("Ground truth: {gold}.\n"
                "Model answer: {pred}.\n"
                "Please verify whether the model answer matches the ground truth. "
                "Respond with either Correct or Wrong only.")

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s]")


def normalize(s: str) -> str:
    s = _PUNCT.sub(" ", (s or "").lower().strip())
    return " ".join(_ARTICLES.sub(" ", s).split())


def exact_match(pred: str, golds: list[str]) -> bool:
    p = normalize(pred)
    for g in golds:
        gn = normalize(g)
        if gn and (p == gn or (len(gn) > 2 and gn in p) or (len(p) > 2 and p in gn)):
            return True
    return False


def mcq_match(pred: str, golds: list[str]) -> bool:
    m = re.match(r"^\(?([A-H])\)?[\.\):\s]", (pred or "").strip() + " ")
    letter = m.group(1) if m else None
    for g in golds:
        gs = str(g).strip().strip("()")
        if letter and gs.upper() == letter.upper():
            return True
        if normalize(gs) and normalize(gs) == normalize(pred):
            return True
    return exact_match(pred, golds)


def yesno_match(pred: str, golds: list[str]) -> bool:
    p = normalize(pred).split()
    g = normalize(golds[0]) if golds else ""
    return bool(g and p and p[0].startswith(g[:3]))


def render_gold(answers: list[str]) -> str:
    alts = []
    for a in answers:
        parts = [p.strip() for p in str(a).split("<AND>") if p.strip()]
        if len(parts) > 1:
            alts.append("(" + " AND ".join(parts) + ")")
        elif parts:
            alts.append(parts[0])
    if not alts:
        return "(no reference answer)"
    return alts[0] if len(alts) == 1 else "any one of: " + " OR ".join(alts)


def label_rule_based(records: list[dict]) -> list[dict]:
    out = []
    for rec in records:
        kind = RULE_BASED.get(rec["dataset"], "exact")
        fn = {"mcq": mcq_match, "yesno": yesno_match}.get(kind, exact_match)
        out.append({"sample_id": rec["sample_id"], "split": rec["split"],
                    "correct": int(fn(rec["answer_text"], rec["answers"]))})
    return out


def label_with_judge(records: list[dict], gpu_memory_utilization: float,
                     max_model_len: int) -> list[dict]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=JUDGE_ID, gpu_memory_utilization=gpu_memory_utilization,
              max_model_len=max_model_len, enforce_eager=True, disable_log_stats=True)
    tok = llm.get_tokenizer()

    prompts = []
    for rec in records:
        msg = [{"role": "user", "content": JUDGE_PROMPT.format(
            gold=render_gold(rec["answers"]),
            pred=rec["answer_text"].strip() or "(empty)")}]
        try:
            prompts.append(tok.apply_chat_template(msg, add_generation_prompt=True,
                                                   tokenize=False))
        except Exception:
            prompts.append(msg[0]["content"])

    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=8))
    labels = []
    for rec, o in zip(records, outs):
        votes = [1 if c.text.strip().lower().startswith("correct") else 0
                 for c in o.outputs]
        labels.append({"sample_id": rec["sample_id"], "split": rec["split"],
                       "correct": int(Counter(votes).most_common(1)[0][0]) if votes else 0})
    del llm
    return labels
