"""Shared Alpaca prompt formatting and response-only loss masking (-100)."""

from __future__ import annotations

from pathlib import Path

TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "configs" / "prompt_template.txt"


def format_example(example: dict, template: str | None = None) -> tuple[str, str]:
    instruction = str(example.get("instruction") or "").strip()
    response = str(example.get("response") or "").strip()
    context = str(example.get("context") or "").strip()
    if not instruction or not response:
        raise ValueError("Dolly example must contain non-empty instruction and response")
    tpl = template or TEMPLATE_PATH.read_text(encoding="utf-8")
    context_section = f"\n### Context:\n{context}\n\n" if context else "\n"
    prompt = tpl.format(instruction=instruction, context_section=context_section)
    return prompt, response


def tokenize_example(example: dict, tokenizer, max_length: int = 512) -> dict:
    prompt, response = format_example(example)
    p = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
    r = tokenizer(response + tokenizer.eos_token, add_special_tokens=False, truncation=False)["input_ids"]
    raw_total = len(p) + len(r)
    # Preserve the response boundary even when an instruction is unusually long.
    p = p[: max(0, max_length - 1)]
    r = r[: max(0, max_length - len(p))]
    input_ids = p + r
    labels = [-100] * len(p) + r
    if len(labels) < len(input_ids):
        labels.extend([-100] * (len(input_ids) - len(labels)))
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "truncated": raw_total > max_length,
        "response_tokens_retained": sum(v != -100 for v in labels),
    }
