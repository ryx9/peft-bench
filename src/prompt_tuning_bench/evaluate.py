import json
import math
import time
from pathlib import Path

from .formatting import format_example, tokenize_example
from .metrics import atomic_json, resolve_run_dir, utcnow, write_artifact_manifest
from .model import load_base_model, load_prompt_tuning_model


def generated_ids(ids, prompt_ids):
    """Return only the newly generated token ids.

    Decoder-only `generate` returns prompt + completion, but PEFT prompt-learning methods generate from
    inputs_embeds, in which case only the completion is returned. Handle both without guessing.
    """
    n = prompt_ids.shape[1]
    if ids.shape[1] >= n and bool((ids[0, :n] == prompt_ids[0]).all()):
        return ids[0, n:]
    return ids[0]


class _TTFTStreamer:
    """Minimal HuggingFace generate streamer that captures time-to-first-token."""

    def __init__(self, torch_mod, start_time):
        self.torch = torch_mod
        self.start_time = start_time
        self.calls = 0
        self.ttft_ms = None

    def put(self, value):
        self.calls += 1
        # First call receives input prompt ids; second call receives the first generated token.
        if self.calls == 2 and self.ttft_ms is None:
            if self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
            self.ttft_ms = (time.perf_counter() - self.start_time) * 1000.0

    def end(self):
        pass


def evaluate(
    model_id,
    run_id='base',
    adapter_path=None,
    split_path='artifacts/data/split_manifest.json',
    output_root='artifacts/runs',
    limit=None,
    warmup_examples=2,
    method=None,
    bits=None,
):
    import torch
    from bert_score import score as bert_score
    from datasets import load_dataset
    from rouge_score import rouge_scorer
    from transformers import AutoTokenizer

    manifest = json.loads(Path(split_path).read_text())
    full_ds = load_dataset('databricks/databricks-dolly-15k', split='train')
    ds = full_ds.select(manifest['split_indices']['test'])
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    resolved_method = (method or ('base' if (not adapter_path and run_id.startswith('base')) else 'prompt_tuning')).lower()
    if bits is not None:
        # Explicit precision override (e.g. an FP16 untuned baseline).
        model = load_base_model(model_id, 4 if int(bits) == 4 else None)
    elif resolved_method == 'base':
        model = load_base_model(model_id, 4)  # untuned baselines are measured with the NF4 base
    else:
        model = load_prompt_tuning_model(model_id, training=False)  # precision from the prompt_tuning config
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    # Warm up CUDA kernels on held-out validation examples (never test) before timing.
    val_indices = manifest['split_indices'].get('validation', [])[:warmup_examples]
    for idx in val_indices:
        w_prompt, _ = format_example(full_ds[int(idx)])
        w_inp = tokenizer(w_prompt, return_tensors='pt').to(model.device)
        with torch.inference_mode():
            model.generate(**w_inp, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    preds = []
    refs = []
    lat = []
    ttfts = []
    gen_tokens = []
    loss_sum = 0.0
    response_token_count = 0

    out = resolve_run_dir(output_root, run_id, method=resolved_method)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / 'predictions.jsonl'
    progress_path = out / 'eval_progress.jsonl'

    completed = 0
    if pred_path.exists() and progress_path.exists():
        pred_lines = [json.loads(line) for line in pred_path.read_text().splitlines() if line.strip()]
        prog_lines = [json.loads(line) for line in progress_path.read_text().splitlines() if line.strip()]
        if len(pred_lines) == len(prog_lines) and len(pred_lines) <= len(ds):
            completed = len(prog_lines)
            for pr, pg in zip(pred_lines, prog_lines):
                preds.append(pr['prediction'])
                refs.append(pr['reference'])
                lat.append(pg['latency_ms'])
                ttfts.append(pg['ttft_ms'])
                gen_tokens.append(pg['gen_tokens'])
                loss_sum += pg['loss_sum']
                response_token_count += pg['response_tokens']

    mode = 'a' if completed > 0 else 'w'
    with pred_path.open(mode) as f, progress_path.open(mode) as pf:
        for idx, ex in enumerate(ds):
            if idx < completed:
                continue
            prompt, ref = format_example(ex)
            inp = tokenizer(prompt, return_tensors='pt').to(model.device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            streamer = _TTFTStreamer(torch, start)
            with torch.inference_mode():
                ids = model.generate(
                    **inp,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    streamer=streamer,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency = (time.perf_counter() - start) * 1000.0
            ttft = streamer.ttft_ms if streamer.ttft_ms is not None else latency
            new_ids = generated_ids(ids, inp['input_ids'])
            gen_tok = int(new_ids.shape[0])
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

            tok = tokenize_example(ex, tokenizer, 512)
            labels = torch.tensor([tok['labels']], device=model.device)
            inputs = torch.tensor([tok['input_ids']], device=model.device)
            with torch.inference_mode():
                out_loss = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels)
            n = tok['response_tokens_retained']
            ex_loss_sum = out_loss.loss.float().item() * n

            preds.append(text)
            refs.append(ref)
            lat.append(latency)
            ttfts.append(ttft)
            gen_tokens.append(gen_tok)
            loss_sum += ex_loss_sum
            response_token_count += n

            f.write(json.dumps({
                'instruction': ex['instruction'],
                'category': ex.get('category'),
                'prediction': text,
                'reference': ref,
            }, ensure_ascii=False) + '\n')
            pf.write(json.dumps({
                'index': idx,
                'latency_ms': latency,
                'ttft_ms': ttft,
                'gen_tokens': gen_tok,
                'loss_sum': ex_loss_sum,
                'response_tokens': n,
            }) + '\n')
            if len(preds) % 25 == 0:
                f.flush()
                pf.flush()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    precision, recall, f1 = bert_score(
        preds,
        refs,
        lang='en',
        verbose=False,
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = [scorer.score(r, p) for p, r in zip(preds, refs)]
    response_loss = loss_sum / response_token_count if response_token_count else None
    decoding_cfg = {
        'batch_size': 1,
        'max_new_tokens': 128,
        'do_sample': False,
        'warmup_examples': len(val_indices),
    }
    metrics = {
        'schema_version': '1.0',
        'run_id': run_id,
        'model_id': model_id,
        'split': 'test',
        'n': len(preds),
        'measured_at': utcnow(),
        'bertscore_precision': precision.mean().item(),
        'bertscore_recall': recall.mean().item(),
        'bertscore_f1': f1.mean().item(),
        **{k: sum(s[k].fmeasure for s in scores) / len(scores) for k in ['rouge1', 'rouge2', 'rougeL']},
        'response_only_loss': response_loss,
        'perplexity': math.exp(response_loss) if response_loss is not None else None,
        'mean_latency_ms': sum(lat) / len(lat) if lat else None,
        'mean_ttft_ms': sum(ttfts) / len(ttfts) if ttfts else None,
        'mean_generation_tokens_per_second': sum(gen_tokens) / sum(lat) * 1000.0 if sum(lat) else None,
        'decoding': decoding_cfg,
    }
    atomic_json(out / 'eval_metrics.json', metrics)

    run_metrics = out / 'metrics.json'
    if run_metrics.exists():
        summary = json.loads(run_metrics.read_text())
        for key in [
            'bertscore_precision',
            'bertscore_recall',
            'bertscore_f1',
            'rouge1',
            'rouge2',
            'rougeL',
            'response_only_loss',
            'perplexity',
        ]:
            summary['evaluation'][key] = metrics[key]
        summary['inference'].update({
            'latency_ms': metrics['mean_latency_ms'],
            'time_to_first_token_ms': metrics['mean_ttft_ms'],
            'tokens_per_second': metrics['mean_generation_tokens_per_second'],
            'batch_size': 1,
            'generation_config': metrics['decoding'],
        })
        summary['timestamps']['last_updated_at'] = utcnow()
        atomic_json(run_metrics, summary)
    write_artifact_manifest(out)
    return metrics


def score_saved_predictions(predictions_path):
    """Score durable generation outputs independently of model inference."""
    import torch
    from bert_score import score as bert_score
    from rouge_score import rouge_scorer

    path = Path(predictions_path)
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    preds = [x['prediction'] for x in rows]
    refs = [x['reference'] for x in rows]
    precision, recall, f1 = bert_score(
        preds,
        refs,
        lang='en',
        verbose=False,
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = [scorer.score(r, p) for p, r in zip(preds, refs)]
    metrics = {
        'schema_version': '1.0',
        'run_id': path.parent.name,
        'split': 'test',
        'n': len(rows),
        'measured_at': utcnow(),
        'bertscore_precision': precision.mean().item(),
        'bertscore_recall': recall.mean().item(),
        'bertscore_f1': f1.mean().item(),
        **{k: sum(s[k].fmeasure for s in scores) / len(scores) for k in ['rouge1', 'rouge2', 'rougeL']},
        'response_only_loss': None,
        'perplexity': None,
        'mean_latency_ms': None,
        'mean_ttft_ms': None,
        'mean_generation_tokens_per_second': None,
        'decoding': {'batch_size': 1, 'max_new_tokens': 128, 'do_sample': False},
        'warnings': ['Response-only loss and inference timings were not retained in the interrupted scoring pass.'],
    }
    atomic_json(path.parent / 'eval_metrics.json', metrics)
    return metrics
