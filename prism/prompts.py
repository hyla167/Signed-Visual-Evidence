from __future__ import annotations

from typing import Any

FREEFORM_SUFFIX = "\nAnswer the question using a single word or phrase."
MCQ_SUFFIX = "\nAnswer with the option's letter from the given choices directly."

LLAVA_FALLBACK = "USER: <image>\n{q} ASSISTANT:"


def build_prompt(processor: Any, question: str) -> str:
    messages = [{"role": "user",
                 "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    try:
        out = processor.apply_chat_template(messages, add_generation_prompt=True,
                                            tokenize=False)
        if isinstance(out, list):
            out = out[0]
        if out:
            return out
    except Exception:
        pass
    return LLAVA_FALLBACK.format(q=question)


def format_question(sample) -> str:
    q = sample["question"].strip()
    if sample.get("choices"):
        letters = "ABCDEFGH"
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(sample["choices"]))
        return f"{q}\n{opts}{MCQ_SUFFIX}"
    return q + FREEFORM_SUFFIX
