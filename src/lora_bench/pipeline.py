from datetime import datetime
from .config import BenchConfig
from .runtime import setup
from .data import load_splits
from .formatting import assert_template_parity
from .model import resolve_optimizer
from . import train as T, evaluate as E, report as R


def run(mode="smoke", model_id=None, seed=1, artifact_root=None, eval_bs=None,
        baseline=False, eval_limit=None, time_limit_h=None, single_gpu=True,
        restore=True, max_steps=None):
    import torch
    assert torch.cuda.is_available(), "cuda gpu required (colab t4 / kaggle t4)"
    assert assert_template_parity()

    plat, root = setup(artifact_root, restore)
    over = {"seed": seed}
    if model_id:
        over["model_id"] = model_id
    if eval_bs is not None:
        over["eval_bs"] = eval_bs
    cfg = BenchConfig.from_yaml(**over)

    smoke = mode == "smoke"
    run_id = cfg.run_id(baseline=baseline, smoke=smoke, stamp=datetime.now().strftime("%m%d%H%M"))
    if smoke:
        max_steps = max_steps or 20
        eval_limit = eval_limit or 25
        if time_limit_h is None:
            time_limit_h = 0.5
    if time_limit_h is None and plat == "kaggle":
        time_limit_h = 10.5

    optimizer, dev = resolve_optimizer(cfg.optimizer)
    deviations = [f"platform={plat}, single_gpu={single_gpu}",
                  "lora fp16 dense (no 4-bit nf4); trainable_percentage denominator = unquantized params"]
    if cfg.eval_bs != 8:
        deviations.append(f"eval_batch_size={cfg.eval_bs} (default 8); memory-only deviation")
    if dev:
        deviations.append(dev)

    ds, ids, manifest = load_splits(cfg, root / "data")
    print(f"gpu: {torch.cuda.get_device_name(0)} | visible: {torch.cuda.device_count()} "
          f"| optim: {optimizer} | run: {run_id}", flush=True)

    if mode in ("smoke", "train"):
        T.train(cfg, root, run_id, ds, ids, manifest, optimizer, deviations,
                max_steps=max_steps, time_limit_h=time_limit_h, single_gpu=single_gpu,
                phase="pilot" if smoke else "benchmark")
    if mode in ("smoke", "eval"):
        E.generate(cfg, root, run_id, ds, ids, baseline=baseline, limit=eval_limit, single_gpu=single_gpu)
        E.score(cfg, root, run_id)
    if mode == "score":
        E.score(cfg, root, run_id)
    if mode == "report":
        R.report(root)
    print("artifacts ->", root / "runs" / run_id, flush=True)
    return run_id
