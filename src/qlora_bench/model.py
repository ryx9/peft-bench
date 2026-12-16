def load_qlora_model(model_id, training=True):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=quant, device_map='auto', torch_dtype=torch.float16)
    if training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05, target_modules=['q_proj','k_proj','v_proj','o_proj'], task_type='CAUSAL_LM', bias='none'))
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        if not trainable or any(p.requires_grad and 'lora_' not in n for n,p in model.named_parameters()):
            raise RuntimeError('Only LoRA adapter parameters may be trainable')
        model.qlora_parameter_counts = (trainable, total)
    return model
