from pathlib import Path
import yaml

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get('schema_version') != '1.0':
        raise ValueError('Unsupported benchmark config schema version')
    if [round(x, 2) for x in cfg['dataset']['fractions']] != [0.8, 0.1, 0.1]:
        raise ValueError('Dataset split fractions must be 80/10/10')
    if len(cfg['models']) != 2 or not cfg['seeds'] or not set(cfg['seeds']).issubset({1, 2, 3}):
        raise ValueError('Expected two models and one or more configured seeds from {1, 2, 3}')
    adalora = cfg['adalora']
    if adalora['bits'] != 4 or adalora['quant_type'] != 'nf4':
        raise ValueError('AdaLoRA benchmark requires a 4-bit NF4 base')
    if not adalora['double_quant'] or adalora['compute_dtype'] != 'float16':
        raise ValueError('AdaLoRA benchmark requires double quantization and FP16 compute')
    if adalora['init_r'] < adalora['target_r'] or adalora['target_r'] <= 0:
        raise ValueError('AdaLoRA requires init_r >= target_r > 0')
    if adalora['tinit'] < 0 or adalora['tfinal'] < 0 or adalora['deltaT'] <= 0:
        raise ValueError('AdaLoRA allocation schedule values are invalid')
    if not 0 < adalora['beta1'] < 1 or not 0 < adalora['beta2'] < 1:
        raise ValueError('AdaLoRA beta values must be between 0 and 1')
    training = cfg['training']
    if training['micro_batch_size'] * training['gradient_accumulation_steps'] != training['effective_batch_size']:
        raise ValueError('Micro batch size and gradient accumulation must equal effective batch size')
    return cfg
