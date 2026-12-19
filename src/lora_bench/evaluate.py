import gc, json, math, os, time
from pathlib import Path
from .formatting import format_example, tokenize_example
from .metrics import atomic_json, utcnow
from .model import load_for_eval


class _TTFT:
    def __init__(self, torch_mod, start):
        self.torch = torch_mod; self.start = start; self.calls = 0; self.ttft_ms = None

    def put(self, value):
        self.calls += 1
        if self.calls == 2 and self.ttft_ms is None:
            self.torch.cuda.synchronize()
            self.ttft_ms = (time.perf_counter() - self.start) * 1000.0

    def end(self):
        pass


def generate(cfg, root, run_id, ds, ids, baseline=False, limit=None, single_gpu=True):
    import torch
    from transformers import AutoTokenizer
    run = Path(root) / "runs" / run_id; run.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    adapter = None if baseline else str(run / "checkpoint")
    model = load_for_eval(cfg.model_id, adapter, single_gpu)
    test = ds.select(ids["test"])
    if limit:
        test = test.select(range(min(limit, len(test))))

    for i in ids["validation"][:2]:
        wp, _ = format_example(ds[int(i)])
        wi = tok(wp, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            model.generate(**wi, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()

    pp, gp = run / "predictions.jsonl", run / "eval_progress.jsonl"
    done = 0
    if pp.exists() and gp.exists():
        a, b = pp.read_text().splitlines(), gp.read_text().splitlines()
        if len(a) == len(b) and len(a) <= len(test):
            done = len(a)
    print(f"eval start | n={len(test)} | already done={done}", flush=True)
    mode = "a" if done else "w"
    with pp.open(mode) as f, gp.open(mode) as pf:
        for idx, ex in enumerate(test):
            if idx < done:
                continue
            prompt, ref = format_example(ex)
            inp = tok(prompt, return_tensors="pt").to(model.device)
            torch.cuda.synchronize(); start = time.perf_counter(); st = _TTFT(torch, start)
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=cfg.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id, streamer=st)
            torch.cuda.synchronize()
            lat = (time.perf_counter() - start) * 1000.0
            ttft = st.ttft_ms if st.ttft_ms is not None else lat
            gen = int(out.shape[1] - inp["input_ids"].shape[1])
            text = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            t = tokenize_example(ex, tok, cfg.max_len)
            lab = torch.tensor([t["labels"]], device=model.device)
            ii = torch.tensor([t["input_ids"]], device=model.device)
            with torch.inference_mode():
                lo = model(input_ids=ii, attention_mask=torch.ones_like(ii), labels=lab)
            n = t["response_tokens_retained"]
            f.write(json.dumps({"instruction": ex["instruction"], "category": ex.get("category"),
                                "prediction": text, "reference": ref}, ensure_ascii=False) + "\n")
            pf.write(json.dumps({"index": idx, "latency_ms": lat, "ttft_ms": ttft, "gen_tokens": gen,
                                 "loss_sum": lo.loss.float().item() * n, "response_tokens": n}) + "\n")
            if (idx + 1) % 25 == 0:
                f.flush(); pf.flush(); os.fsync(f.fileno()); os.fsync(pf.fileno())
                print(f"  {idx+1}/{len(test)} | {lat:.0f} ms/ex", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()


def score(cfg, root, run_id):
    from bert_score import score as bert_score
    from bert_score.utils import lang2model
    from rouge_score import rouge_scorer
    run = Path(root) / "runs" / run_id
    rows = [json.loads(l) for l in (run / "predictions.jsonl").read_text().splitlines() if l.strip()]
    prog = [json.loads(l) for l in (run / "eval_progress.jsonl").read_text().splitlines() if l.strip()]
    preds = [r["prediction"] for r in rows]; refs = [r["reference"] for r in rows]
    P, R, F = bert_score(preds, refs, lang="en", verbose=False, device="cuda")
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [sc.score(r, p) for p, r in zip(preds, refs)]
    ls = sum(p["loss_sum"] for p in prog); nt = sum(p["response_tokens"] for p in prog)
    lat = [p["latency_ms"] for p in prog]; ttft = [p["ttft_ms"] for p in prog]
    rl = ls / nt if nt else None
    em = {"schema_version": "1.0", "run_id": run_id, "model_id": cfg.model_id, "method": cfg.method,
          "split": "test", "n": len(rows), "measured_at": utcnow(),
          "bertscore_precision": P.mean().item(), "bertscore_recall": R.mean().item(),
          "bertscore_f1": F.mean().item(),
          **{k: sum(s[k].fmeasure for s in scores) / len(scores) for k in ["rouge1", "rouge2", "rougeL"]},
          "bertscore_model": lang2model["en"], "bertscore_rescale_with_baseline": False,
          "response_only_loss": rl, "perplexity": math.exp(rl) if rl else None,
          "mean_latency_ms": sum(lat) / len(lat), "mean_ttft_ms": sum(ttft) / len(ttft),
          "mean_generation_tokens_per_second": sum(p["gen_tokens"] for p in prog) / sum(lat) * 1000.0,
          "decoding": {"batch_size": 1, "max_new_tokens": cfg.max_new_tokens,
                       "do_sample": False, "warmup_examples": 2}}
    atomic_json(run / "eval_metrics.json", em)
    mp = run / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        for k in ["bertscore_precision", "bertscore_recall", "bertscore_f1",
                  "rouge1", "rouge2", "rougeL", "response_only_loss", "perplexity"]:
            m["evaluation"][k] = em[k]
        m["inference"].update({"latency_ms": em["mean_latency_ms"],
                               "time_to_first_token_ms": em["mean_ttft_ms"],
                               "tokens_per_second": em["mean_generation_tokens_per_second"],
                               "batch_size": 1, "generation_config": em["decoding"]})
        m["timestamps"]["last_updated_at"] = utcnow(); atomic_json(mp, m)
    print(json.dumps({k: em[k] for k in ["n", "bertscore_f1", "rouge1", "rouge2", "rougeL",
                                         "response_only_loss", "perplexity", "mean_latency_ms"]}, indent=2))
    return em
