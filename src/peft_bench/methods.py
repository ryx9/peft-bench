"""Method registry, normalization, and CLI argument resolution for PEFT-Bench."""

from __future__ import annotations

ALL_METHODS: tuple[str, ...] = ("lora", "qlora", "ia3", "adalora", "prompt_tuning")

METHOD_LABELS: dict[str, str] = {
    "base": "Base",
    "lora": "LoRA",
    "qlora": "QLoRA",
    "ia3": "IA3",
    "adalora": "AdaLoRA",
    "prompt_tuning": "Prompt Tuning",
}

METHOD_ALIASES: dict[str, str] = {
    "lora": "lora",
    "lora-fp16": "lora",
    "qlora": "qlora",
    "q-lora": "qlora",
    "ia3": "ia3",
    "ia³": "ia3",
    "ia^3": "ia3",
    "adalora": "adalora",
    "ada-lora": "adalora",
    "prompt_tuning": "prompt_tuning",
    "prompt-tuning": "prompt_tuning",
    "prompttuning": "prompt_tuning",
    "pt": "prompt_tuning",
    "base": "base",
}

TRAINABLE_PARAM_SUBSTR: dict[str, str] = {
    "lora": "lora_",
    "qlora": "lora_",
    "ia3": "ia3_",
    "adalora": "lora_",
    "prompt_tuning": "prompt_encoder",
}


def normalize_method(name: str, *, allow_base: bool = False) -> str:
    """Normalize a method name or alias to its canonical registry key."""
    key = str(name or "").strip().lower().replace(" ", "_")
    canonical = METHOD_ALIASES.get(key)
    valid = (*ALL_METHODS, "base") if allow_base else ALL_METHODS
    if canonical not in valid:
        raise ValueError(
            f"Unknown PEFT method {name!r}. Valid options: {', '.join(valid)} (or 'all')."
        )
    return canonical


def parse_methods(raw: str | list[str] | tuple[str, ...] | None, *, allow_base: bool = False) -> list[str]:
    """Parse CLI/API method selectors (None, 'all', single name, comma- or space-separated list).

    Defaults to all 5 PEFT methods when omitted or 'all'.
    """
    if raw is None:
        return list(ALL_METHODS)

    tokens: list[str] = []
    items = [raw] if isinstance(raw, str) else list(raw)
    for item in items:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                tokens.append(part)

    if not tokens or any(t.lower() == "all" for t in tokens):
        return list(ALL_METHODS)

    resolved: list[str] = []
    for token in tokens:
        canonical = normalize_method(token, allow_base=allow_base)
        if canonical not in resolved:
            resolved.append(canonical)
    return resolved


def parse_models(raw: str | list[str] | tuple[str, ...] | None, cfg: dict) -> list[str]:
    """Resolve model labels (e.g. '1.5B', '3B') or full HF IDs against config."""
    configured = [m["id"] for m in cfg["models"]]
    if raw is None:
        return list(configured)

    label_map: dict[str, str] = {}
    for entry in cfg["models"]:
        mid = entry["id"]
        label = str(entry.get("label", "")).strip()
        label_map[mid.lower()] = mid
        label_map[mid.split("/")[-1].lower()] = mid
        if label:
            label_map[label.lower()] = mid
            label_map[label.lower().replace(".", "")] = mid

    tokens: list[str] = []
    items = [raw] if isinstance(raw, str) else list(raw)
    for item in items:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                tokens.append(part)

    if not tokens or any(t.lower() == "all" for t in tokens):
        return list(configured)

    resolved: list[str] = []
    for token in tokens:
        mid = label_map.get(token.lower(), token)
        if mid not in resolved:
            resolved.append(mid)
    return resolved


def parse_seeds(raw: str | list[int | str] | tuple[int | str, ...] | None, cfg: dict) -> list[int]:
    """Parse seed selectors, defaulting to configured seeds."""
    if raw is None:
        return [int(s) for s in cfg["seeds"]]

    tokens: list[str] = []
    items = [raw] if isinstance(raw, (str, int)) else list(raw)
    for item in items:
        for part in str(item).split(","):
            part = part.strip()
            if part:
                tokens.append(part)

    resolved: list[int] = []
    for token in tokens:
        seed = int(token)
        if seed not in resolved:
            resolved.append(seed)
    return resolved


def model_short_tag(model_id: str) -> str:
    """Short canonical tag for run IDs (e.g. 'Qwen/Qwen2.5-1.5B' -> '15b')."""
    low = model_id.lower()
    if "1.5b" in low or "15b" in low:
        return "15b"
    if "3b" in low:
        return "3b"
    return model_id.split("/")[-1].lower().replace(".", "").replace("_", "-")


def default_run_id(model_id: str, method: str, seed: int | None = None, *, pilot: bool = False) -> str:
    """Generate the canonical run ID matching artifacts/runs/<method>/<run_id>."""
    tag = model_short_tag(model_id)
    if method == "base":
        return f"base-qwen25-{tag}"
    dashed = normalize_method(method).replace("_", "-")
    if pilot:
        return f"pilot-qwen25-{tag}-{dashed}-s{seed}"
    return f"qwen25-{tag}-{dashed}-seed-{seed}"


def format_method_label(method: str | None) -> str:
    if not method:
        return "PEFT"
    key = str(method).strip().lower()
    return METHOD_LABELS.get(key, str(method).upper())
