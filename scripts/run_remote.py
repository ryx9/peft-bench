#!/usr/bin/env python3
"""Unified remote GPU runner (Colab / Kaggle) delegating to `python -m peft_bench`.

Examples:
    # Run all 5 methods (default) across all models on GPU 0:
    python scripts/run_remote.py --step run --output-root /kaggle/working/artifacts/runs

    # Run a single method or list of methods:
    python scripts/run_remote.py --step run --methods qlora --models 1.5B
    python scripts/run_remote.py --step run --methods lora qlora ia3 --models 1.5B 3B
    python scripts/run_remote.py --step pilot --methods adalora,prompt_tuning --models 1.5B
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PINNED_NO_TORCH = [
    "PyYAML==6.0.2",
    "jsonschema==4.23.0",
    "transformers==5.24.1",
    "peft==0.22.0",
    "datasets==5.0.1",
    "accelerate==1.16.0",
    "bitsandbytes==0.51.0",
    "bert-score==0.3.13",
    "rouge-score==0.1.2",
    "matplotlib==3.10.0",
]


def _run(cmd: list[str], env: dict[str, str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, env=env, cwd=str(REPO))


def main() -> int:
    p = argparse.ArgumentParser(description="Unified Colab/Kaggle entry point for PEFT-Bench.")
    p.add_argument("--step", choices=["install", "pilot", "train", "evaluate", "run"], default="run")
    p.add_argument("-m", "--methods", nargs="+", default=None, help="Methods to run (default: all 5).")
    p.add_argument("--models", nargs="+", default=None, help="Model labels/IDs (default: all configured).")
    p.add_argument("--seeds", nargs="+", default=None, help="Seeds (default: all configured).")
    p.add_argument("--gpu", default="0", help="Single CUDA_VISIBLE_DEVICES index for fair VRAM/timing comparability.")
    p.add_argument("--output-root", default=os.environ.get("PEFT_BENCH_OUTPUT_ROOT", "artifacts/runs"))
    p.add_argument("--data-dir", default=str(REPO / "artifacts" / "data"))
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--include-base", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    if a.step == "install":
        _run([sys.executable, "-m", "pip", "install", "-q", *PINNED_NO_TORCH], env)
        _run([
            sys.executable,
            "-c",
            "import torch, peft, transformers; "
            "print(torch.__version__, peft.__version__, transformers.__version__, "
            "torch.cuda.is_available(), torch.cuda.device_count())",
        ], env)
        return 0

    cli = [sys.executable, "-m", "peft_bench"]
    subcmd = "run" if a.step in ("run", "pilot") else a.step
    cmd = [*cli, subcmd, "--output-root", str(a.output_root)]
    if subcmd in ("run", "train"):
        cmd.extend(["--data-dir", str(a.data_dir)])
    else:
        cmd.extend(["--split-path", str(Path(a.data_dir) / "split_manifest.json")])

    if a.methods:
        cmd.extend(["--methods", *a.methods])
    if a.models:
        cmd.extend(["--models", *a.models])
    if a.seeds:
        cmd.extend(["--seeds", *a.seeds])
    if a.step == "pilot":
        cmd.extend(["--max-steps", "2", "--eval-limit", "5", "--skip-report"])
    if a.eval_batch_size is not None and subcmd in ("run", "train"):
        cmd.extend(["--eval-batch-size", str(a.eval_batch_size)])
    if a.include_base and subcmd in ("run", "evaluate"):
        cmd.append("--include-base")
    if a.resume and subcmd in ("run", "train"):
        cmd.append("--resume")
    if a.dry_run:
        cmd.append("--dry-run")

    _run(cmd, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
