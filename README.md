# LoRA benchmark

Reproducible LoRA fine-tuning benchmark for Qwen2.5-1.5B and Qwen2.5-3B on Dolly-15k.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lora.txt
pip install -e .
```

## Run

```sh
python scripts/run_lora.py --mode smoke --model Qwen/Qwen2.5-1.5B
python scripts/run_lora.py --mode train --model Qwen/Qwen2.5-1.5B --eval-bs 8
python scripts/run_lora.py --mode eval --model Qwen/Qwen2.5-1.5B
python scripts/run_lora.py --mode train --model Qwen/Qwen2.5-3B --eval-bs 2
python scripts/run_lora.py --mode eval --model Qwen/Qwen2.5-3B
python scripts/run_lora.py --mode report
```

Open `notebooks/lora_bench.ipynb` in Colab or Kaggle. The first cell clones this repo only when needed, enters it, and installs the LoRA dependencies.
