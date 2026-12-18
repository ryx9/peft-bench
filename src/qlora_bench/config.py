from pathlib import Path
import yaml

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    assert cfg.get('schema_version') == '1.0'
    assert [round(x, 2) for x in cfg['dataset']['fractions']] == [0.8, 0.1, 0.1]
    assert len(cfg['models']) == 2 and len(cfg['seeds']) >= 1 and set(cfg['seeds']).issubset({1, 2, 3})
    assert cfg['qlora']['bits'] == 4 and cfg['qlora']['quant_type'] == 'nf4'
    assert cfg['qlora']['double_quant'] and cfg['qlora']['compute_dtype'] == 'float16'
    assert cfg['training']['micro_batch_size'] * cfg['training']['gradient_accumulation_steps'] == cfg['training']['effective_batch_size']
    if 'adalora' in cfg:
        adalora = cfg['adalora']
        assert adalora['bits'] == 4 and adalora['quant_type'] == 'nf4'
        assert adalora['double_quant'] == cfg['qlora']['double_quant']
        assert adalora['compute_dtype'] == cfg['qlora']['compute_dtype']
        assert adalora['target_modules'] == cfg['qlora']['target_modules']
        assert adalora['alpha'] == cfg['qlora']['alpha']
        assert adalora['dropout'] == cfg['qlora']['dropout']
        assert adalora['init_r'] >= adalora['target_r'] > 0
        assert adalora['tinit'] >= 0 and adalora['tfinal'] >= 0 and adalora['deltaT'] > 0
        assert 0 < adalora['beta1'] < 1 and 0 < adalora['beta2'] < 1
    return cfg
