import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel


def load_base(model_id, single_gpu=True):
    dm = {"": 0} if single_gpu else "auto"
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map=dm)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map=dm)


def build_lora(model, cfg):
    model.config.use_cache = False
    model.enable_input_require_grads()
    m = get_peft_model(model, LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
                                         target_modules=list(cfg.targets), task_type="CAUSAL_LM", bias="none"))
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in m.parameters())
    bad = [n for n, p in m.named_parameters() if p.requires_grad and "lora_" not in n]
    if not tr or bad:
        raise RuntimeError(f"only lora params may train; got {bad[:5]}")
    m.lora_counts = (tr, tot)
    m.print_trainable_parameters()
    return m


def load_for_eval(model_id, adapter_path=None, single_gpu=True):
    m = load_base(model_id, single_gpu)
    if adapter_path:
        m = PeftModel.from_pretrained(m, adapter_path)
    m.eval()
    return m


def resolve_optimizer(preferred="paged_adamw_8bit"):
    if "8bit" in preferred or preferred.startswith("paged"):
        try:
            import bitsandbytes  # noqa: F401
            return preferred, None
        except Exception:
            return "adamw_torch", "bitsandbytes unavailable -> adamw_torch (optimizer deviation)"
    return preferred, None
