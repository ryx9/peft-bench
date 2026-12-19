import gc, json, random, time
from pathlib import Path
from .formatting import tokenize_example
from .metrics import atomic_json, utcnow, dir_mb, initial_metrics
from .model import load_base, build_lora


def train(cfg, root, run_id, ds, ids, manifest, optimizer, deviations,
          max_steps=None, time_limit_h=None, single_gpu=True, phase="benchmark"):
    import torch
    from transformers import (AutoTokenizer, TrainingArguments, Trainer,
                              TrainerCallback, DataCollatorForSeq2Seq)
    from transformers.trainer_utils import get_last_checkpoint

    random.seed(cfg.seed); torch.manual_seed(cfg.seed); torch.cuda.manual_seed_all(cfg.seed)
    run = Path(root) / "runs" / run_id; run.mkdir(parents=True, exist_ok=True)
    mp = run / "metrics.json"; prior = 0.0
    if mp.exists():
        m = json.loads(mp.read_text())
        if m["status"] == "completed":
            print("run already completed (immutable); use mode='eval'"); return m
        prior = float(m.get("training", {}).get("accumulated_seconds") or 0.0)
        m["deviations"].append(f"resumed segment (prior_seconds={prior:.1f})")
    else:
        m = initial_metrics(cfg, run_id, phase, optimizer, manifest["sha256"], deviations)
        (run / "config.json").write_text(json.dumps(
            {"model_id": cfg.model_id, "seed": cfg.seed, "method": cfg.method, "max_steps": max_steps}, indent=2))
    m["status"] = "running"
    m["timestamps"]["started_at"] = m["timestamps"]["started_at"] or utcnow()
    atomic_json(mp, m)

    tok = AutoTokenizer.from_pretrained(cfg.model_id); tok.pad_token = tok.eos_token
    raw = {k: ds.select(v).map(lambda x: tokenize_example(x, tok, cfg.max_len),
                               remove_columns=ds.column_names) for k, v in ids.items()}
    m["dataset"]["tokenization_summary"] = {
        k: {"examples": len(raw[k]),
            "truncated_examples": sum(1 for x in raw[k]["truncated"] if x),
            "total_input_tokens": sum(len(x) for x in raw[k]["input_ids"]),
            "total_response_tokens": sum(int(x) for x in raw[k]["response_tokens_retained"])}
        for k in ("train", "validation")}
    tokenized = {k: raw[k].remove_columns(["truncated", "response_tokens_retained"]) for k in raw}
    print("tokenization:", json.dumps(m["dataset"]["tokenization_summary"]), flush=True)

    model = build_lora(load_base(cfg.model_id, single_gpu), cfg)
    tr, tot = model.lora_counts
    m["adapter"].update({"trainable_parameters": tr, "trainable_percentage": 100.0 * tr / tot,
                         "parameter_count_basis": "unquantized fp16 dense"})
    m["model"].update({"parameters": tot, "revision": getattr(model.config, "_commit_hash", None)})
    atomic_json(mp, m)

    import inspect
    _sig = inspect.signature(TrainingArguments.__init__).parameters
    _eval_key = 'eval_strategy' if 'eval_strategy' in _sig else 'evaluation_strategy'
    args = TrainingArguments(**{_eval_key: 'epoch'},
        output_dir=str(run / "trainer"), num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.micro_bs, gradient_accumulation_steps=cfg.grad_accum,
        per_device_eval_batch_size=cfg.eval_bs, learning_rate=cfg.lr, logging_steps=10,
        save_strategy="steps", save_steps=100, save_total_limit=2,
        gradient_checkpointing=True, fp16=True,
        optim=optimizer, report_to=[], max_steps=max_steps if max_steps else -1,
        seed=cfg.seed, remove_unused_columns=False)

    log = (run / "train_log.jsonl").open("a"); t0 = time.time()

    class CB(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **k):
            log.write(json.dumps({"step": state.global_step, "time_utc": utcnow(), **(logs or {})}) + "\n")
            log.flush()
            if logs and "loss" in logs:
                m["training"]["train_loss"].append({"step": state.global_step, "loss": logs["loss"]})
            if logs and "eval_loss" in logs:
                m["training"]["response_only_validation_loss"].append({"step": state.global_step, "loss": logs["eval_loss"]})
            m["training"]["accumulated_seconds"] = prior + (time.time() - t0)
            m["timestamps"]["last_updated_at"] = utcnow(); atomic_json(mp, m)

        def on_step_end(self, a, state, control, **k):
            if time_limit_h and (time.time() - t0) > time_limit_h * 3600:
                print("time guard: saving checkpoint and stopping cleanly", flush=True)
                control.should_save = True; control.should_training_stop = True

    trainer = Trainer(model=model, args=args, train_dataset=tokenized["train"],
                      eval_dataset=tokenized["validation"],
                      data_collator=DataCollatorForSeq2Seq(tokenizer=tok, padding=True, label_pad_token_id=-100),
                      callbacks=[CB()])
    ck = get_last_checkpoint(str(run / "trainer"))
    if ck:
        print("resuming from", ck, flush=True)
    torch.cuda.reset_peak_memory_stats()
    res = trainer.train(resume_from_checkpoint=ck)
    elapsed = prior + (time.time() - t0)
    finished = trainer.state.global_step >= trainer.state.max_steps

    m["training"].update({"accumulated_seconds": elapsed, "training_time_seconds": elapsed,
                          "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
                          "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / 2**20})
    tot_tok = m["dataset"]["tokenization_summary"]["train"]["total_input_tokens"]
    processed = tot_tok * cfg.epochs if finished else (tot_tok / len(tokenized["train"])) * trainer.state.global_step * cfg.grad_accum
    m["training"]["tokens_per_second"] = processed / elapsed if elapsed else None

    if finished:
        ckdir = run / "checkpoint"; trainer.save_model(str(ckdir))
        m["training"]["final_train_loss"] = res.training_loss
        m["adapter"].update({"adapter_size_mb": dir_mb(ckdir), "checkpoint_path": str(ckdir), "checkpoint_saved": True})
        m["status"] = "completed"; m["timestamps"]["completed_at"] = utcnow()
        print(f"train done | {elapsed/3600:.2f} h | peak {m['training']['peak_vram_allocated_mb']:.0f} mb "
              f"| adapter {m['adapter']['adapter_size_mb']:.2f} mb", flush=True)
    else:
        m["status"] = "partial"
        print(f"train partial {trainer.state.global_step}/{trainer.state.max_steps} | {elapsed/3600:.2f} h", flush=True)
    m["timestamps"]["last_updated_at"] = utcnow(); atomic_json(mp, m); log.close()
    del trainer, model; gc.collect(); torch.cuda.empty_cache()
    return m
