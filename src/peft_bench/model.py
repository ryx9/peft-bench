"""Unified frozen base model and PEFT adapter loader for all 5 benchmark methods."""

from __future__ import annotations

from pathlib import Path

from .config import get_method_config, load_config
from .methods import TRAINABLE_PARAM_SUBSTR, normalize_method


def check_trainable_parameters(model, method: str) -> tuple[int, int]:
    """Verify ONLY the target PEFT adapter parameters require gradients."""
    canonical = normalize_method(method)
    substr = TRAINABLE_PARAM_SUBSTR[canonical]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    bad = [n for n, p in model.named_parameters() if p.requires_grad and substr not in n]
    if not trainable or bad:
        raise RuntimeError(
            f"Only {canonical.upper()} ('{substr}') adapter parameters may be trainable; "
            f"trainable={trainable}, unexpected={bad[:5]}"
        )
    return trainable, total


def load_base_model(
    model_id: str,
    *,
    bits: int | None = 4,
    quant_type: str = "nf4",
    double_quant: bool = True,
    device_map="auto",
):
    """Load frozen base model in 4-bit NF4 (bits=4) or dense FP16 (bits=16/None)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kwargs = {"device_map": device_map, "torch_dtype": torch.float16}
    if bits == 4:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_type,
            bnb_4bit_use_double_quant=bool(double_quant),
            bnb_4bit_compute_dtype=torch.float16,
        )
    return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)


def build_peft_config(
    method: str,
    method_cfg: dict,
    *,
    model_id: str | None = None,
    total_steps: int | None = None,
):
    """Instantiate the PEFT config object for LoRA, QLoRA, IA3, AdaLoRA, or Prompt Tuning."""
    canonical = normalize_method(method)

    if canonical in ("lora", "qlora"):
        from peft import LoraConfig

        return LoraConfig(
            r=int(method_cfg["rank"]),
            lora_alpha=int(method_cfg["alpha"]),
            lora_dropout=float(method_cfg["dropout"]),
            target_modules=list(method_cfg["target_modules"]),
            task_type="CAUSAL_LM",
            bias="none",
        )

    if canonical == "ia3":
        from peft import IA3Config

        return IA3Config(
            target_modules=list(method_cfg["target_modules"]),
            feedforward_modules=list(method_cfg["feedforward_modules"]),
            task_type="CAUSAL_LM",
        )

    if canonical == "adalora":
        from peft import AdaLoraConfig

        if total_steps is None or total_steps <= 0:
            raise ValueError("AdaLoRA requires a positive total_steps value for rank scheduling")
        return AdaLoraConfig(
            init_r=int(method_cfg["init_r"]),
            target_r=int(method_cfg["target_r"]),
            beta1=float(method_cfg["beta1"]),
            beta2=float(method_cfg["beta2"]),
            tinit=int(method_cfg["tinit"]),
            tfinal=int(method_cfg["tfinal"]),
            deltaT=int(method_cfg["deltaT"]),
            lora_alpha=int(method_cfg["alpha"]),
            lora_dropout=float(method_cfg["dropout"]),
            target_modules=list(method_cfg["target_modules"]),
            task_type="CAUSAL_LM",
            bias="none",
            total_step=int(total_steps),
        )

    if canonical == "prompt_tuning":
        from peft import PromptTuningConfig, PromptTuningInit

        use_text = method_cfg.get("init", "text") == "text"
        return PromptTuningConfig(
            task_type="CAUSAL_LM",
            num_virtual_tokens=int(method_cfg["num_virtual_tokens"]),
            prompt_tuning_init=PromptTuningInit.TEXT if use_text else PromptTuningInit.RANDOM,
            prompt_tuning_init_text=method_cfg.get("init_text") if use_text else None,
            tokenizer_name_or_path=model_id if use_text else None,
        )

    raise ValueError(f"Unsupported PEFT method: {method}")


def load_peft_model(
    model_id: str,
    method: str = "qlora",
    *,
    training: bool = True,
    config_path: str | Path | None = None,
    method_cfg: dict | None = None,
    total_steps: int | None = None,
    bits_override: int | None = None,
):
    """Load the base model and (when training=True) attach the requested PEFT adapter."""
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training

    canonical = normalize_method(method, allow_base=True)
    if canonical == "base":
        bits = 4 if bits_override is None else bits_override
        return load_base_model(model_id, bits=bits, quant_type="nf4", double_quant=True)

    cfg = method_cfg if method_cfg is not None else get_method_config(load_config(config_path), canonical)
    bits = cfg.get("bits", 4) if bits_override is None else bits_override
    quant_type = cfg.get("quant_type") or "nf4"
    double_quant = bool(cfg.get("double_quant", True))

    model = load_base_model(
        model_id,
        bits=4 if bits == 4 else None,
        quant_type=quant_type,
        double_quant=double_quant,
    )
    if not training:
        return model

    if bits == 4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        if hasattr(model, "config"):
            model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    peft_config = build_peft_config(canonical, cfg, model_id=model_id, total_steps=total_steps)
    model = get_peft_model(model, peft_config)

    # FP16 AMP cannot unscale FP16 gradients: keep tiny soft-prompt params in FP32.
    if canonical == "prompt_tuning":
        for _, param in model.named_parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()

    model.peft_parameter_counts = check_trainable_parameters(model, canonical)
    return model
