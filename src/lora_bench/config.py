from dataclasses import dataclass, asdict
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "lora"
SPLIT_SHA256 = "0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52"
REFERENCE_RAW = "https://raw.githubusercontent.com/ryx9/qlora-bench/master"


@dataclass
class BenchConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B"
    seed: int = 1
    method: str = "LoRA-fp16"
    dataset_id: str = "databricks/databricks-dolly-15k"
    split_seed: int = 2025
    split_sha256: str = SPLIT_SHA256
    reference_raw: str = REFERENCE_RAW
    max_len: int = 512
    epochs: int = 3
    micro_bs: int = 1
    grad_accum: int = 16
    eval_bs: int = 8
    lr: float = 2e-4
    optimizer: str = "paged_adamw_8bit"
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    max_new_tokens: int = 128

    @property
    def tag(self):
        return "qwen25-15b" if "1.5B" in self.model_id else "qwen25-3b"

    def run_id(self, baseline=False, smoke=False, stamp=""):
        if smoke:
            return f"smoke-{self.tag}-s{self.seed}-{stamp}"
        return f"{'base-fp16-' if baseline else ''}{self.tag}-lora-seed-{self.seed}"

    @classmethod
    def from_yaml(cls, path=None, **overrides):
        p = Path(path) if path else CONFIG_DIR / "benchmark.yaml"
        y = yaml.safe_load(p.read_text())
        kw = dict(
            method=y.get("method", "LoRA-fp16"),
            dataset_id=y["dataset"]["id"], split_seed=y["dataset"]["split_seed"],
            max_len=y["dataset"]["max_sequence_length"],
            epochs=y["training"]["epochs"], micro_bs=y["training"]["micro_batch_size"],
            grad_accum=y["training"]["gradient_accumulation_steps"],
            eval_bs=y["training"]["eval_batch_size"], lr=y["training"]["learning_rate"],
            optimizer=y["training"]["optimizer"],
            rank=y["lora"]["rank"], alpha=y["lora"]["alpha"], dropout=y["lora"]["dropout"],
            targets=tuple(y["lora"]["target_modules"]),
            max_new_tokens=y["evaluation"]["max_new_tokens"],
        )
        kw.update(overrides)
        return cls(**kw)

    def to_dict(self):
        return asdict(self)
