def load_peft_model(model_id, method='qlora', method_cfg=None, training=True, total_steps=None):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import get_peft_model, prepare_model_for_kbit_training

    method = (method or 'qlora').lower()
    if method not in {'qlora', 'adalora'}:
        raise ValueError(f'Unsupported PEFT method: {method}')

    method_cfg = method_cfg or {}
    bits = method_cfg.get('bits', 4)
    quant_type = method_cfg.get('quant_type', 'nf4')
    if bits != 4 or quant_type != 'nf4':
        raise ValueError(f'{method} is configured for the shared 4-bit NF4 benchmark precision')
    if method == 'adalora' and training:
        if total_steps is None or total_steps <= 0:
            raise ValueError('AdaLoRA requires the planned total number of optimizer steps')
        required = (
            'init_r', 'target_r', 'beta1', 'beta2', 'tinit', 'tfinal', 'deltaT',
            'alpha', 'dropout', 'target_modules',
        )
        missing = [key for key in required if key not in method_cfg]
        if missing:
            raise ValueError(f'Missing AdaLoRA configuration values: {", ".join(missing)}')

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_use_double_quant=method_cfg.get('double_quant', True),
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quant, device_map='auto', torch_dtype=torch.float16
    )
    if training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        if method == 'qlora':
            from peft import LoraConfig

            peft_config = LoraConfig(
                r=method_cfg.get('rank', 8),
                lora_alpha=method_cfg.get('alpha', 16),
                lora_dropout=method_cfg.get('dropout', 0.05),
                target_modules=method_cfg.get('target_modules', ['q_proj', 'k_proj', 'v_proj', 'o_proj']),
                task_type='CAUSAL_LM',
                bias='none',
            )
        else:
            from peft import AdaLoraConfig

            peft_config = AdaLoraConfig(
                init_r=method_cfg['init_r'],
                target_r=method_cfg['target_r'],
                beta1=method_cfg['beta1'],
                beta2=method_cfg['beta2'],
                tinit=method_cfg['tinit'],
                tfinal=method_cfg['tfinal'],
                deltaT=method_cfg['deltaT'],
                lora_alpha=method_cfg['alpha'],
                lora_dropout=method_cfg['dropout'],
                target_modules=method_cfg['target_modules'],
                task_type='CAUSAL_LM',
                bias='none',
                total_step=total_steps,
            )

        model = get_peft_model(model, peft_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        if not trainable or any(p.requires_grad and 'lora_' not in n for n,p in model.named_parameters()):
            raise RuntimeError('Only LoRA adapter parameters may be trainable')
        model.peft_parameter_counts = (trainable, total)
        if method == 'qlora':
            model.qlora_parameter_counts = (trainable, total)
    return model


def load_qlora_model(model_id, training=True):
    return load_peft_model(model_id, method='qlora', training=training)
