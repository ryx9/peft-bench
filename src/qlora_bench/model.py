def load_peft_model(model_id, method='qlora', training=True):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import get_peft_model, prepare_model_for_kbit_training

    method = (method or 'qlora').lower()
    if method not in ('qlora', 'ia3'):
        raise ValueError(f'Unsupported PEFT method: {method}')

    if method == 'ia3':
        from .config import load_config
        method_cfg = load_config('configs/benchmark.yaml')['ia3']
        target_modules = method_cfg['target_modules']
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=method_cfg['quant_type'],
            bnb_4bit_use_double_quant=method_cfg['double_quant'],
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map='auto', torch_dtype=torch.float16)
    if training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if method == 'ia3':
            from peft import IA3Config
            peft_config = IA3Config(
                target_modules=target_modules,
                feedforward_modules=method_cfg['feedforward_modules'],
                task_type='CAUSAL_LM',
            )
            trainable_name = 'ia3_'
        else:
            from peft import LoraConfig
            peft_config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=.05,
                target_modules=target_modules,
                task_type='CAUSAL_LM',
                bias='none',
            )
            trainable_name = 'lora_'
        model = get_peft_model(model, peft_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        if not trainable or any(p.requires_grad and trainable_name not in n for n, p in model.named_parameters()):
            raise RuntimeError(f'Only {method.upper()} adapter parameters may be trainable')
        model.peft_parameter_counts = (trainable, total)
        if method == 'qlora':
            model.qlora_parameter_counts = (trainable, total)
    return model


def load_qlora_model(model_id, training=True):
    return load_peft_model(model_id, method='qlora', training=training)
