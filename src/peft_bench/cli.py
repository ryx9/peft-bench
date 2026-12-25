"""Unified CLI for PEFT-Bench (runs all 5 PEFT methods by default, or any single/list via --methods)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, get_method_config, load_config
from .methods import (
    ALL_METHODS,
    default_run_id,
    format_method_label,
    parse_methods,
    parse_models,
    parse_seeds,
)
from .metrics import resolve_run_dir


def _add_selector_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-m",
        "--methods",
        "--method",
        dest="methods",
        nargs="+",
        default=None,
        help=(
            f"PEFT method(s) to run: 'all' (default) or one/more of {', '.join(ALL_METHODS)} "
            "(accepts space-separated or comma-separated names, e.g. `--methods lora qlora` or `--methods lora,qlora`)."
        ),
    )
    parser.add_argument(
        "--models",
        "--model",
        dest="models",
        nargs="+",
        default=None,
        help="Model label(s) or HF ID(s) to run (e.g. `1.5B`, `3B`, `Qwen/Qwen2.5-1.5B`). Default: all configured models.",
    )
    parser.add_argument(
        "--seeds",
        "--seed",
        dest="seeds",
        nargs="+",
        default=None,
        help="Random seed(s) to run (default: all configured seeds).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to unified benchmark YAML config (default: configs/benchmark.yaml).",
    )


def _is_run_completed(output_root: str | Path, run_id: str, method: str) -> bool:
    mp = resolve_run_dir(output_root, run_id, method=method) / "metrics.json"
    if not mp.exists():
        return False
    try:
        return json.loads(mp.read_text(encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def _is_eval_completed(output_root: str | Path, run_id: str, method: str) -> bool:
    ep = resolve_run_dir(output_root, run_id, method=method) / "eval_metrics.json"
    return ep.exists()


def _plan_jobs(cfg: dict, methods: list[str], models: list[str], seeds: list[int], *, pilot: bool = False, run_id: str | None = None) -> list[dict]:
    jobs = []
    for method in methods:
        m_cfg = get_method_config(cfg, method)
        for model_id in models:
            for seed in seeds:
                rid = run_id if (run_id and len(methods) == 1 and len(models) == 1 and len(seeds) == 1) else default_run_id(model_id, method, seed, pilot=pilot)
                jobs.append({
                    "method": method,
                    "model_id": model_id,
                    "seed": seed,
                    "run_id": rid,
                    "bits": m_cfg.get("bits", 4),
                    "learning_rate": m_cfg.get("learning_rate", cfg["training"]["learning_rate"]),
                    "optimizer": m_cfg.get("optimizer", cfg["training"]["optimizer"]),
                })
    return jobs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="peft-bench",
        description=(
            "Unified PEFT Benchmark CLI — runs all 5 methods (LoRA, QLoRA, IA3, AdaLoRA, Prompt Tuning) "
            "by default, or any single method / list via --methods."
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # list-methods
    lm = sub.add_parser("list-methods", help="List supported PEFT methods and their configured hyperparameters.")
    lm.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))

    # validate-config
    vc = sub.add_parser("validate-config", help="Validate the unified benchmark YAML configuration.")
    vc.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))

    # prepare-data
    pd = sub.add_parser("prepare-data", help="Download Dolly-15k and write the deterministic 80/10/10 split manifest.")
    pd.add_argument("--output", default="artifacts/data")
    pd.add_argument("--seed", type=int, default=2025)
    pd.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))

    # run (full end-to-end pipeline)
    rn = sub.add_parser("run", help="Run full benchmark pipeline (prepare-data -> train -> evaluate -> report).")
    _add_selector_args(rn)
    rn.add_argument("--data-dir", default="artifacts/data")
    rn.add_argument("--output-root", default="artifacts/runs")
    rn.add_argument("--registry-dir", default="artifacts/registry")
    rn.add_argument("--reports-dir", default="artifacts/reports")
    rn.add_argument("--max-steps", type=int, default=None, help="Limit optimizer steps per run (pilot/smoke mode).")
    rn.add_argument("--eval-limit", type=int, default=None, help="Limit evaluated test examples per run.")
    rn.add_argument("--eval-batch-size", type=int, default=None, help="Override per_device_eval_batch_size during training.")
    rn.add_argument("--include-base", action="store_true", help="Also evaluate untuned base checkpoints if missing.")
    rn.add_argument("--resume", action="store_true", help="Resume interrupted training runs from last Trainer checkpoint.")
    rn.add_argument("--no-skip-completed", dest="skip_completed", action="store_false", help="Do not skip already-completed runs.")
    rn.add_argument("--skip-report", action="store_true", help="Skip final aggregation and report generation.")
    rn.add_argument("--dry-run", action="store_true", help="Print the resolved execution plan without running GPU jobs.")
    rn.set_defaults(skip_completed=True)

    # train
    tr = sub.add_parser("train", help="Train one, several, or all PEFT methods.")
    _add_selector_args(tr)
    tr.add_argument("--run-id", default=None, help="Custom run ID (only when running a single method/model/seed).")
    tr.add_argument("--data-dir", default="artifacts/data")
    tr.add_argument("--output-root", default="artifacts/runs")
    tr.add_argument("--max-steps", type=int, default=None)
    tr.add_argument("--eval-batch-size", type=int, default=None)
    tr.add_argument("--resume", action="store_true")
    tr.add_argument("--skip-completed", action="store_true", help="Skip runs whose metrics.json already has status='completed'.")
    tr.add_argument("--dry-run", action="store_true")

    # evaluate
    ev = sub.add_parser("evaluate", help="Evaluate trained adapters (and/or base models) on the held-out test set.")
    _add_selector_args(ev)
    ev.add_argument("--run-id", default=None, help="Custom run ID (single evaluation).")
    ev.add_argument("--adapter", default=None, help="Explicit adapter checkpoint directory (single evaluation).")
    ev.add_argument("--include-base", action="store_true", help="Also evaluate untuned base models.")
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--bits", type=int, default=None, help="Override base model precision (4 or 16).")
    ev.add_argument("--split-path", default="artifacts/data/split_manifest.json")
    ev.add_argument("--output-root", default="artifacts/runs")
    ev.add_argument("--skip-completed", action="store_true")
    ev.add_argument("--dry-run", action="store_true")

    # aggregate
    ag = sub.add_parser("aggregate", help="Validate and aggregate run metrics into artifacts/registry.")
    ag.add_argument("-m", "--methods", "--method", dest="methods", nargs="+", default=None)
    ag.add_argument("--runs", default="artifacts/runs")
    ag.add_argument("--out", default="artifacts/registry")
    ag.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))

    # report
    rp = sub.add_parser("report", help="Generate summary tables, plots, and Markdown report.")
    rp.add_argument("-m", "--methods", "--method", dest="methods", nargs="+", default=None)
    rp.add_argument("--runs", default="artifacts/runs")
    rp.add_argument("--registry", default="artifacts/registry")
    rp.add_argument("--reports", default="artifacts/reports")
    rp.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))

    # score-predictions & validate-metrics
    sp = sub.add_parser("score-predictions", help="Score a saved predictions.jsonl file offline.")
    sp.add_argument("path")

    vm = sub.add_parser("validate-metrics", help="Validate a metrics.json file against schemas/metrics.schema.json.")
    vm.add_argument("path")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "list-methods":
        cfg = load_config(args.config)
        rows = []
        for m in ALL_METHODS:
            mc = get_method_config(cfg, m)
            rows.append({
                "method": m,
                "label": format_method_label(m),
                "bits": mc.get("bits"),
                "learning_rate": mc.get("learning_rate", cfg["training"]["learning_rate"]),
                "optimizer": mc.get("optimizer", cfg["training"]["optimizer"]),
                "target_modules": mc.get("target_modules", []),
            })
        print(json.dumps({"methods": rows}, indent=2))
        return 0

    if args.cmd == "validate-config":
        cfg = load_config(args.config)
        print(json.dumps({
            "valid": True,
            "methods": list(ALL_METHODS),
            "models": [m["id"] for m in cfg["models"]],
            "seeds": cfg["seeds"],
        }, indent=2))
        return 0

    if args.cmd == "prepare-data":
        from .data import prepare_data
        cfg = load_config(args.config)
        manifest = prepare_data(args.output, seed=args.seed, dataset_id=cfg["dataset"]["id"])
        print(json.dumps({"split_sizes": manifest["split_sizes"], "sha256": manifest["sha256"]}, indent=2))
        return 0

    if args.cmd == "train":
        cfg = load_config(args.config)
        methods = parse_methods(args.methods)
        models = parse_models(args.models, cfg)
        seeds = parse_seeds(args.seeds, cfg)
        if args.run_id and (len(methods) * len(models) * len(seeds) != 1):
            raise SystemExit("--run-id can only be used when training a single (method, model, seed) combination.")
        jobs = _plan_jobs(cfg, methods, models, seeds, pilot=bool(args.max_steps), run_id=args.run_id)
        if args.dry_run:
            print(json.dumps({"action": "train", "jobs": jobs}, indent=2))
            return 0
        from .train import run_train
        for job in jobs:
            if args.skip_completed and _is_run_completed(args.output_root, job["run_id"], job["method"]):
                print(f"[skip] already completed: {job['method']} / {job['run_id']}")
                continue
            print(f"[train] {job['method']} | {job['model_id']} | seed={job['seed']} | run_id={job['run_id']}", flush=True)
            run_train(
                job["model_id"],
                job["seed"],
                job["run_id"],
                method=job["method"],
                data_dir=args.data_dir,
                output_root=args.output_root,
                config_path=args.config,
                max_steps=args.max_steps,
                eval_batch_size=args.eval_batch_size,
                resume=args.resume,
            )
        return 0

    if args.cmd == "evaluate":
        cfg = load_config(args.config)
        methods = parse_methods(args.methods, allow_base=True)
        models = parse_models(args.models, cfg)
        seeds = parse_seeds(args.seeds, cfg)
        eval_jobs = []
        if args.include_base:
            for mid in models:
                eval_jobs.append({
                    "method": "base",
                    "model_id": mid,
                    "run_id": default_run_id(mid, "base"),
                    "adapter": None,
                })
        for method in methods:
            if method == "base":
                for mid in models:
                    eval_jobs.append({
                        "method": "base",
                        "model_id": mid,
                        "run_id": args.run_id or default_run_id(mid, "base"),
                        "adapter": None,
                    })
                continue
            for mid in models:
                for seed in seeds:
                    rid = args.run_id if (args.run_id and len(methods) == 1 and len(models) == 1 and len(seeds) == 1) else default_run_id(mid, method, seed)
                    adapter = args.adapter or str(resolve_run_dir(args.output_root, rid, method=method) / "checkpoint")
                    eval_jobs.append({
                        "method": method,
                        "model_id": mid,
                        "run_id": rid,
                        "adapter": adapter,
                    })
        if args.dry_run:
            print(json.dumps({"action": "evaluate", "jobs": eval_jobs}, indent=2))
            return 0
        from .evaluate import evaluate
        results = []
        for job in eval_jobs:
            if args.skip_completed and _is_eval_completed(args.output_root, job["run_id"], job["method"]):
                print(f"[skip] already evaluated: {job['method']} / {job['run_id']}")
                continue
            print(f"[evaluate] {job['method']} | {job['model_id']} | run_id={job['run_id']}", flush=True)
            res = evaluate(
                job["model_id"],
                job["run_id"],
                job["adapter"],
                method=job["method"],
                split_path=args.split_path,
                output_root=args.output_root,
                config_path=args.config,
                limit=args.limit,
                bits_override=args.bits,
            )
            results.append(res)
        print(json.dumps(results if len(results) != 1 else results[0], indent=2))
        return 0

    if args.cmd == "run":
        cfg = load_config(args.config)
        methods = parse_methods(args.methods)
        models = parse_models(args.models, cfg)
        seeds = parse_seeds(args.seeds, cfg)
        jobs = _plan_jobs(cfg, methods, models, seeds, pilot=bool(args.max_steps))
        plan = {
            "action": "run",
            "methods": methods,
            "models": models,
            "seeds": seeds,
            "include_base": args.include_base,
            "max_steps": args.max_steps,
            "eval_limit": args.eval_limit,
            "skip_completed": args.skip_completed,
            "jobs": jobs,
        }
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return 0

        split_path = Path(args.data_dir) / "split_manifest.json"
        if not split_path.exists():
            from .data import prepare_data
            print(f"[prepare-data] writing {split_path}", flush=True)
            prepare_data(args.data_dir, seed=int(cfg["dataset"]["split_seed"]), dataset_id=cfg["dataset"]["id"])

        from .evaluate import evaluate
        from .train import run_train

        if args.include_base:
            for mid in models:
                base_rid = default_run_id(mid, "base")
                if args.skip_completed and _is_eval_completed(args.output_root, base_rid, "base"):
                    print(f"[skip] base already evaluated: {base_rid}")
                    continue
                print(f"[evaluate] base | {mid} | run_id={base_rid}", flush=True)
                evaluate(
                    mid,
                    base_rid,
                    None,
                    method="base",
                    split_path=split_path,
                    output_root=args.output_root,
                    config_path=args.config,
                    limit=args.eval_limit,
                )

        for job in jobs:
            run_dir = resolve_run_dir(args.output_root, job["run_id"], method=job["method"])
            if args.skip_completed and _is_run_completed(args.output_root, job["run_id"], job["method"]):
                print(f"[skip] train already completed: {job['method']} / {job['run_id']}")
            else:
                print(f"[train] {job['method']} | {job['model_id']} | seed={job['seed']} | run_id={job['run_id']}", flush=True)
                run_train(
                    job["model_id"],
                    job["seed"],
                    job["run_id"],
                    method=job["method"],
                    data_dir=args.data_dir,
                    output_root=args.output_root,
                    config_path=args.config,
                    max_steps=args.max_steps,
                    eval_batch_size=args.eval_batch_size,
                    resume=args.resume,
                )

            if args.skip_completed and _is_eval_completed(args.output_root, job["run_id"], job["method"]):
                print(f"[skip] eval already completed: {job['method']} / {job['run_id']}")
            else:
                print(f"[evaluate] {job['method']} | {job['model_id']} | run_id={job['run_id']}", flush=True)
                evaluate(
                    job["model_id"],
                    job["run_id"],
                    run_dir / "checkpoint",
                    method=job["method"],
                    split_path=split_path,
                    output_root=args.output_root,
                    config_path=args.config,
                    limit=args.eval_limit,
                )

        if not args.skip_report:
            from .reporting import build_report
            print(f"[report] building unified report for methods={methods}", flush=True)
            build_report(
                runs_dir=args.output_root,
                registry_dir=args.registry_dir,
                reports_dir=args.reports_dir,
                config_path=args.config,
                methods=methods,
            )
        return 0

    if args.cmd == "aggregate":
        from .reporting import aggregate
        methods = parse_methods(args.methods)
        res = aggregate(args.runs, args.out, config_path=args.config, methods=methods)
        print(json.dumps({
            "methods": res["methods"],
            "planned_runs": res["planned_runs"],
            "completed_runs": res["completed_runs"],
            "registry_dir": args.out,
        }, indent=2))
        return 0

    if args.cmd == "report":
        from .reporting import build_report
        methods = parse_methods(args.methods)
        res = build_report(
            runs_dir=args.runs,
            registry_dir=args.registry,
            reports_dir=args.reports,
            config_path=args.config,
            methods=methods,
        )
        print(json.dumps({
            "methods": res["methods"],
            "planned_runs": res["planned_runs"],
            "completed_runs": res["completed_runs"],
            "report": str(Path(args.reports) / "report.md"),
        }, indent=2))
        return 0

    if args.cmd == "score-predictions":
        from .evaluate import score_saved_predictions
        print(json.dumps(score_saved_predictions(args.path), indent=2))
        return 0

    if args.cmd == "validate-metrics":
        from .reporting import validate_metrics
        validate_metrics(json.loads(Path(args.path).read_text(encoding="utf-8")))
        print("valid")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
