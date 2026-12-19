from functools import lru_cache
from pathlib import Path
from .config import CONFIG_DIR


@lru_cache(maxsize=2)
def load_template(path=None):
    p = Path(path) if path else CONFIG_DIR / "prompt_template.txt"
    return p.read_text()


def format_example(example, template=None):
    template = load_template() if template is None else template
    instruction = str(example.get("instruction") or "").strip()
    response = str(example.get("response") or "").strip()
    context = str(example.get("context") or "").strip()
    if not instruction or not response:
        raise ValueError("dolly example needs non-empty instruction and response")
    ctx = f"\n### Context:\n{context}\n\n" if context else "\n"
    return template.format(instruction=instruction, context_section=ctx), response


def tokenize_example(example, tokenizer, max_length=512, template=None):
    prompt, response = format_example(example, template)
    p = tokenizer(prompt, add_special_tokens=True, truncation=False)["input_ids"]
    r = tokenizer(response + tokenizer.eos_token, add_special_tokens=False, truncation=False)["input_ids"]
    p = p[:max(0, max_length - 1)]
    r = r[:max(0, max_length - len(p))]
    ids = p + r
    labels = [-100] * len(p) + r
    if len(labels) < len(ids):
        labels += [-100] * (len(ids) - len(labels))
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "truncated": len(p) + len(r) > max_length,
            "response_tokens_retained": sum(v != -100 for v in labels)}


def assert_template_parity(template=None):
    """reference benchmark ships a 169-byte template ending with a newline."""
    t = load_template() if template is None else template
    assert len(t.encode()) == 169, f"prompt template must be 169 bytes, got {len(t.encode())}"
    assert t.endswith("### Response:\n"), "template must end with '### Response:\\n'"
    return True
