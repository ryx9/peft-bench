#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lora_bench import run  # noqa: E402

p = argparse.ArgumentParser(description="lora fp16 sft benchmark (dolly-15k / qwen2.5)")
p.add_argument("--mode", choices=["smoke", "train", "eval", "score", "report"], default="smoke")
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--artifact-root", default=None)
p.add_argument("--eval-bs", type=int, default=None)
p.add_argument("--baseline", action="store_true")
p.add_argument("--eval-limit", type=int, default=None)
p.add_argument("--time-limit-h", type=float, default=None)
p.add_argument("--max-steps", type=int, default=None)
p.add_argument("--multi-gpu", action="store_true")
a = p.parse_args()

run(mode=a.mode, model_id=a.model, seed=a.seed, artifact_root=a.artifact_root,
    eval_bs=a.eval_bs, baseline=a.baseline, eval_limit=a.eval_limit,
    time_limit_h=a.time_limit_h, max_steps=a.max_steps, single_gpu=not a.multi_gpu)
