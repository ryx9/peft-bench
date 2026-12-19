import json
from pathlib import Path


def report(root):
    """collect all local lora runs into one csv. no cross-method comparison here."""
    import pandas as pd
    root = Path(root); recs = []
    for d in sorted((root / "runs").iterdir()):
        f = d / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        e, t, a, i = m["evaluation"], m["training"], m["adapter"], m["inference"]
        recs.append({"run_id": m["run_id"], "model": m["model"]["id"], "method": m["method"],
                     "status": m["status"], "seed": m["seed"],
                     "bertscore_f1": e["bertscore_f1"], "rouge1": e["rouge1"],
                     "rouge2": e["rouge2"], "rougeL": e["rougeL"],
                     "response_only_loss": e["response_only_loss"], "perplexity": e["perplexity"],
                     "trainable_params": a["trainable_parameters"],
                     "trainable_pct": a["trainable_percentage"],
                     "adapter_mb": a["adapter_size_mb"],
                     "eval_bs": t.get("eval_batch_size"),
                     "peak_vram_mb": t["peak_vram_allocated_mb"],
                     "train_hours": (t["training_time_seconds"] or 0) / 3600,
                     "train_tok_s": t["tokens_per_second"],
                     "latency_ms": i["latency_ms"], "ttft_ms": i["time_to_first_token_ms"]})
    df = pd.DataFrame(recs)
    out = root / "lora_results.csv"
    df.to_csv(out, index=False)
    print("\n=== lora runs ===\n", df.round(4).to_string(index=False))
    print("saved ->", out)
    return df
