from pathlib import Path
import yaml

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    assert cfg.get('schema_version') == '1.0'
    assert [round(x, 2) for x in cfg['dataset']['fractions']] == [0.8, 0.1, 0.1]
    assert len(cfg['models']) == 2 and len(cfg['seeds']) >= 1 and set(cfg['seeds']).issubset({1, 2, 3})
    assert cfg['qlora']['bits'] == 4 and cfg['qlora']['quant_type'] == 'nf4'
    if 'ia3' in cfg:
        assert cfg['ia3']['bits'] == 4 and cfg['ia3']['quant_type'] == 'nf4'
        assert cfg['ia3']['feedforward_modules']
        assert set(cfg['ia3']['feedforward_modules']).issubset(cfg['ia3']['target_modules'])
    assert cfg['training']['micro_batch_size'] * cfg['training']['gradient_accumulation_steps'] == cfg['training']['effective_batch_size']
    return cfg
