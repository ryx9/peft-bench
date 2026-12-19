from pathlib import Path
import yaml

def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    assert cfg.get('schema_version') == '1.0'
    assert [round(x, 2) for x in cfg['dataset']['fractions']] == [0.8, 0.1, 0.1]
    assert len(cfg['models']) == 2 and len(cfg['seeds']) >= 1 and set(cfg['seeds']).issubset({1, 2, 3})
    pt = cfg['prompt_tuning']
    assert pt.get('bits') in (None, 4, 16), 'prompt_tuning.bits must be null, 16 or 4'
    assert int(pt['num_virtual_tokens']) > 0
    assert pt.get('init', 'text') in ('text', 'random')
    assert pt.get('init', 'text') != 'text' or str(pt.get('init_text') or '').strip(), 'init=text needs init_text'
    assert float(pt['learning_rate']) > 0
    assert cfg['training']['micro_batch_size'] * cfg['training']['gradient_accumulation_steps'] == cfg['training']['effective_batch_size']
    return cfg
