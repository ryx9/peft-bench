"""lora fp16 benchmark. importing this package pins single-gpu + cache env before torch loads."""
import os

if os.environ.get("LORA_BENCH_SINGLE_GPU", "1") == "1":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

from .config import BenchConfig  # noqa: E402
from .pipeline import run        # noqa: E402

__all__ = ["BenchConfig", "run"]
