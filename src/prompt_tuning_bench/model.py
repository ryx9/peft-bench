"""Frozen Qwen2.5 base model + PEFT Prompt Tuning (learned virtual-token embeddings)."""
from pathlib import Path as _Path

CONFIG_PATH = _Path(__file__).resolve().parents[2] / 'configs' / 'benchmark.yaml'

# Every trainable parameter name must contain this (PEFT stores the soft prompt in `prompt_encoder`).
TRAINABLE_SUBSTR = 'prompt_encoder'


def load_method_config(config_path=None):
    """Return the `prompt_tuning:` block of benchmark.yaml."""
    import yaml
    cfg = yaml.safe_load(_Path(config_path or CONFIG_PATH).read_text())
    return cfg['prompt_tuning']


def check_trainable(model):
    """Count parameters and make sure ONLY the soft prompt is trainable."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if not trainable or any(p.requires_grad and TRAINABLE_SUBSTR not in n for n, p in model.named_parameters()):
        raise RuntimeError(f"Only '{TRAINABLE_SUBSTR}' (soft prompt) parameters may be trainable")
    return trainable, total


def load_base_model(model_id, bits=4):
    """Frozen base model: bits=4 -> NF4 (double quant, FP16 compute); None/16 -> plain FP16."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if bits == 4:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16)
        return AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map='auto', torch_dtype=torch.float16)
    return AutoModelForCausalLM.from_pretrained(model_id, device_map='auto', torch_dtype=torch.float16)


def load_prompt_tuning_model(model_id, training=True, method_cfg=None):
    """Base model (+ soft prompt when training). For evaluation only the base is loaded; the adapter is attached later."""
    import torch
    from peft import PromptTuningConfig, PromptTuningInit, get_peft_model
    cfg = method_cfg or load_method_config()
    bits = cfg.get('bits')
    model = load_base_model(model_id, 4 if bits == 4 else None)
    if not training:
        return model
    if bits == 4:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.enable_input_require_grads()
    use_text = cfg.get('init', 'text') == 'text'
    pt_cfg = PromptTuningConfig(
        task_type='CAUSAL_LM',
        num_virtual_tokens=int(cfg['num_virtual_tokens']),
        prompt_tuning_init=PromptTuningInit.TEXT if use_text else PromptTuningInit.RANDOM,
        prompt_tuning_init_text=cfg['init_text'] if use_text else None,
        tokenizer_name_or_path=model_id if use_text else None,
    )
    model = get_peft_model(model, pt_cfg)
    # fp16 AMP cannot unscale fp16 gradients: keep the (tiny) trainable soft prompt in fp32.
    for _, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.parameter_counts = check_trainable(model)
    return model
