"""Unified held-out test evaluation (BERTScore, ROUGE, PPL, latency/TTFT) for all PEFT methods."""

from __future__ import annotations

import gc
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

from .config import get_method_config, load_config
from .formatting import format_example, tokenize_example
from .methods import default_run_id, normalize_method
from .metrics import atomic_json, resolve_run_dir, utcnow, write_artifact_manifest
from .model import load_peft_model


def generated_ids(ids, prompt_ids):
    """Extract only newly generated token IDs (works for both standard LM and Prompt Tuning)."""
    n = prompt_ids.shape[1]
    if ids.shape[1] >= n and bool((ids[0, :n] == prompt_ids[0]).all()):
        return ids[0, n:]
    return ids[0]


def _forward_model_for_loss(model, method: str, adapter_loaded: bool):
    """Return the callable model for response-only cross-entropy evaluation."""
    if not adapter_loaded or method != "adalora":
        return model
    tuner = getattr(model, "base_model", None)
    forward_model = getattr(tuner, "model", None)
    if forward_model is None:
        raise RuntimeError("Loaded AdaLoRA adapter does not expose its underlying model for evaluation loss")
    return forward_model


class _TTFTStreamer:
    """Minimal HuggingFace generate streamer capturing time-to-first-token (TTFT)."""

    def __init__(self, torch_mod, start_time: float):
        self.torch = torch_mod
        self.start_time = start_time
        self.calls = 0
        self.ttft_ms: float | None = None

    def put(self, value) -> None:
        self.calls += 1
        if self.calls == 2 and self.ttft_ms is None:
            if self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
            self.ttft_ms = (time.perf_counter() - self.start_time) * 1000.0

    def end(self) -> None:
        pass


def evaluate(
    model_id: str,
    run_id: str | None = None,
    adapter_path: str | Path | None = None,
    *,
    method: str | None = None,
    split_path: str | Path = "artifacts/data/split_manifest.json",
    output_root: str | Path = "artifacts/runs",
    config_path: str | Path | None = None,
    limit: int | None = None,
    warmup_examples: int | None = None,
    bits_override: int | None = None,
) -> dict:
    """Evaluate a base model or PEFT adapter on the held-out Dolly-15k test split."""
    import torch
    from bert_score import score as bert_score
    from datasets import load_dataset
    from rouge_score import rouge_scorer
    from transformers import AutoTokenizer

    cfg = load_config(config_path)
    eval_cfg = cfg["evaluation"]
    max_new_tokens = int(eval_cfg["max_new_tokens"])
    do_sample = bool(eval_cfg["do_sample"])
    max_seq_len = int(cfg["dataset"]["max_sequence_length"])
    n_warmup = int(eval_cfg.get("warmup_examples", 2) if warmup_examples is None else warmup_examples)

    inferred = method or ("base" if (not adapter_path and (run_id or "base").startswith("base")) else "qlora")
    resolved_method = normalize_method(inferred, allow_base=True)
    resolved_run_id = run_id or default_run_id(model_id, resolved_method, seed=1 if resolved_method != "base" else None)

    def inference_autocast():
        if torch.cuda.is_available():
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    manifest = json.loads(Path(split_path).read_text(encoding="utf-8"))
    full_ds = load_dataset(cfg["dataset"]["id"], split="train")
    ds = full_ds.select(manifest["split_indices"]["test"])
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    method_cfg = None if resolved_method == "base" else get_method_config(cfg, resolved_method)
    model = load_peft_model(
        model_id,
        method=resolved_method,
        training=False,
        method_cfg=method_cfg,
        bits_override=bits_override,
    )
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))
    loss_model = _forward_model_for_loss(model, resolved_method, adapter_loaded=bool(adapter_path))
    model.eval()

    # Warm up CUDA kernels on held-out validation examples (never test) before timing.
    val_indices = manifest["split_indices"].get("validation", [])[:n_warmup]
    for idx in val_indices:
        w_prompt, _ = format_example(full_ds[int(idx)])
        w_inp = tokenizer(w_prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode(), inference_autocast():
            model.generate(**w_inp, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    preds, refs, lat, ttfts, gen_tokens = [], [], [], [], []
    loss_sum = 0.0
    response_token_count = 0

    out = resolve_run_dir(output_root, resolved_run_id, method=resolved_method)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    progress_path = out / "eval_progress.jsonl"

    completed = 0
    if pred_path.exists() and progress_path.exists():
        pred_lines = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        prog_lines = [json.loads(line) for line in progress_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(pred_lines) == len(prog_lines) and len(pred_lines) <= len(ds):
            completed = len(prog_lines)
            for pr, pg in zip(pred_lines, prog_lines):
                preds.append(pr["prediction"])
                refs.append(pr["reference"])
                lat.append(pg["latency_ms"])
                ttfts.append(pg["ttft_ms"])
                gen_tokens.append(pg["gen_tokens"])
                loss_sum += pg["loss_sum"]
                response_token_count += pg["response_tokens"]

    mode = "a" if completed > 0 else "w"
    with pred_path.open(mode, encoding="utf-8") as f, progress_path.open(mode, encoding="utf-8") as pf:
        for idx, ex in enumerate(ds):
            if idx < completed:
                continue
            prompt, ref = format_example(ex)
            inp = tokenizer(prompt, return_tensors="pt").to(model.device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            streamer = _TTFTStreamer(torch, start)
            with torch.inference_mode(), inference_autocast():
                ids = model.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    pad_token_id=tokenizer.eos_token_id,
                    streamer=streamer,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency = (time.perf_counter() - start) * 1000.0
            ttft = streamer.ttft_ms if streamer.ttft_ms is not None else latency
            new_ids = generated_ids(ids, inp["input_ids"])
            gen_tok = int(new_ids.shape[0])
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

            tok = tokenize_example(ex, tokenizer, max_seq_len)
            labels = torch.tensor([tok["labels"]], device=model.device)
            inputs = torch.tensor([tok["input_ids"]], device=model.device)
            with torch.inference_mode(), inference_autocast():
                out_loss = loss_model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels)
            n = tok["response_tokens_retained"]
            ex_loss_sum = out_loss.loss.float().item() * n

            preds.append(text)
            refs.append(ref)
            lat.append(latency)
            ttfts.append(ttft)
            gen_tokens.append(gen_tok)
            loss_sum += ex_loss_sum
            response_token_count += n

            f.write(json.dumps({
                "instruction": ex["instruction"],
                "category": ex.get("category"),
                "prediction": text,
                "reference": ref,
            }, ensure_ascii=False) + "\n")
            pf.write(json.dumps({
                "index": idx,
                "latency_ms": latency,
                "ttft_ms": ttft,
                "gen_tokens": gen_tok,
                "loss_sum": ex_loss_sum,
                "response_tokens": n,
            }) + "\n")
            if len(preds) % 25 == 0:
                f.flush()
                pf.flush()

    del model, loss_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    precision, recall, f1 = bert_score(
        preds,
        refs,
        lang="en",
        verbose=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [scorer.score(r, p) for p, r in zip(preds, refs)]
    response_loss = loss_sum / response_token_count if response_token_count else None
    decoding_cfg = {
        "batch_size": int(eval_cfg["batch_size"]),
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "warmup_examples": len(val_indices),
    }
    metrics = {
        "schema_version": "1.0",
        "run_id": resolved_run_id,
        "model_id": model_id,
        "method": resolved_method,
        "split": "test",
        "n": len(preds),
        "measured_at": utcnow(),
        "bertscore_precision": precision.mean().item(),
        "bertscore_recall": recall.mean().item(),
        "bertscore_f1": f1.mean().item(),
        **{k: sum(s[k].fmeasure for s in scores) / len(scores) for k in ("rouge1", "rouge2", "rougeL")},
        "response_only_loss": response_loss,
        "perplexity": math.exp(response_loss) if response_loss is not None else None,
        "mean_latency_ms": sum(lat) / len(lat) if lat else None,
        "mean_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else None,
        "mean_generation_tokens_per_second": sum(gen_tokens) / sum(lat) * 1000.0 if sum(lat) else None,
        "decoding": decoding_cfg,
    }
    atomic_json(out / "eval_metrics.json", metrics)

    run_metrics = out / "metrics.json"
    if run_metrics.exists():
        summary = json.loads(run_metrics.read_text(encoding="utf-8"))
        for key in (
            "bertscore_precision",
            "bertscore_recall",
            "bertscore_f1",
            "rouge1",
            "rouge2",
            "rougeL",
            "response_only_loss",
            "perplexity",
        ):
            summary["evaluation"][key] = metrics[key]
        summary["inference"].update({
            "latency_ms": metrics["mean_latency_ms"],
            "time_to_first_token_ms": metrics["mean_ttft_ms"],
            "tokens_per_second": metrics["mean_generation_tokens_per_second"],
            "batch_size": 1,
            "generation_config": metrics["decoding"],
        })
        summary["timestamps"]["last_updated_at"] = utcnow()
        atomic_json(run_metrics, summary)
    write_artifact_manifest(out)
    return metrics


def score_saved_predictions(predictions_path: str | Path) -> dict:
    """Score saved generation outputs (predictions.jsonl) independently of model inference."""
    import torch
    from bert_score import score as bert_score
    from rouge_score import rouge_scorer

    path = Path(predictions_path)
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    preds = [x["prediction"] for x in rows]
    refs = [x["reference"] for x in rows]
    precision, recall, f1 = bert_score(
        preds,
        refs,
        lang="en",
        verbose=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [scorer.score(r, p) for p, r in zip(preds, refs)]
    metrics = {
        "schema_version": "1.0",
        "run_id": path.parent.name,
        "split": "test",
        "n": len(rows),
        "measured_at": utcnow(),
        "bertscore_precision": precision.mean().item(),
        "bertscore_recall": recall.mean().item(),
        "bertscore_f1": f1.mean().item(),
        **{k: sum(s[k].fmeasure for s in scores) / len(scores) for k in ("rouge1", "rouge2", "rougeL")},
        "response_only_loss": None,
        "perplexity": None,
        "mean_latency_ms": None,
        "mean_ttft_ms": None,
        "mean_generation_tokens_per_second": None,
        "decoding": {"batch_size": 1, "max_new_tokens": 128, "do_sample": False},
        "warnings": ["Response-only loss and inference timings were not retained in offline prediction scoring."],
    }
    atomic_json(path.parent / "eval_metrics.json", metrics)
    return metrics
