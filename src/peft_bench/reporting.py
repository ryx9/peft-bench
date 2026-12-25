"""Unified multi-method aggregation, CSV/JSON tables, charts, and Markdown reporting."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .config import load_config
from .methods import ALL_METHODS, format_method_label, normalize_method, parse_methods
from .metrics import atomic_json, utcnow

QUALITY_FIELDS = [
    "bertscore_precision",
    "bertscore_recall",
    "bertscore_f1",
    "rouge1",
    "rouge2",
    "rougeL",
    "response_only_loss",
    "perplexity",
]

EFFICIENCY_FIELDS = [
    "trainable_parameters",
    "trainable_percentage",
    "adapter_size_mb",
    "training_time_seconds",
    "training_time_hours",
    "tokens_per_second",
    "peak_vram_allocated_mb",
    "peak_vram_reserved_mb",
    "inference_latency_ms",
    "inference_ttft_ms",
    "inference_tokens_per_second",
]

DELTA_FIELDS = [
    "delta_bertscore_f1",
    "delta_rougeL",
    "delta_response_only_loss",
    "delta_perplexity",
]

METHOD_COLORS = {
    "lora": "#0B5394",
    "qlora": "#08736A",
    "ia3": "#915200",
    "adalora": "#B91C1C",
    "prompt_tuning": "#6B21A8",
}


def validate_metrics(m: dict, schema_path: str | Path = "schemas/metrics.schema.json") -> None:
    import jsonschema

    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    jsonschema.validate(m, schema)


def _infer_base_model_id(run_id: str, payload: dict) -> str | None:
    if payload.get("model_id"):
        return payload["model_id"]
    low = run_id.lower()
    if "15b" in low or "1.5b" in low:
        return "Qwen/Qwen2.5-1.5B"
    if "3b" in low:
        return "Qwen/Qwen2.5-3B"
    return None


def _summary_stats(nums: list[float]) -> dict:
    if not nums:
        return {"n": 0, "mean": None, "sample_std": None}
    mean = sum(nums) / len(nums)
    std = math.sqrt(sum((x - mean) ** 2 for x in nums) / (len(nums) - 1)) if len(nums) > 1 else None
    return {"n": len(nums), "mean": mean, "sample_std": std}


def _infer_method(m: dict, metrics_path: Path | None = None, runs_dir: str | Path | None = None) -> str:
    explicit = m.get("method")
    if explicit:
        return normalize_method(str(explicit), allow_base=True)
    if metrics_path is not None and runs_dir is not None:
        parent = Path(metrics_path).parent.parent
        if parent.resolve() != Path(runs_dir).resolve():
            try:
                return normalize_method(parent.name, allow_base=True)
            except ValueError:
                return parent.name.lower()
    q_method = m.get("quantization", {}).get("method")
    if q_method:
        try:
            return normalize_method(str(q_method), allow_base=True)
        except ValueError:
            return str(q_method).lower()
    return "qlora"


def _extract_run_flat(m: dict, base_by_model: dict) -> dict:
    model_id = m["model"]["id"]
    ev = m.get("evaluation", {})
    tr = m.get("training", {})
    ad = m.get("adapter", {})
    inf = m.get("inference", {})
    t_sec = tr.get("training_time_seconds")
    tokens_per_sec = tr.get("tokens_per_second")
    if tokens_per_sec is None and t_sec and t_sec > 0:
        tok_sum = m.get("dataset", {}).get("tokenization_summary", {}).get("train", {}).get("total_input_tokens")
        epochs = tr.get("epochs", 3)
        if tok_sum:
            tokens_per_sec = (tok_sum * epochs) / t_sec

    row = {
        "run_id": m["run_id"],
        "method": m.get("method", _infer_method(m)),
        "phase": m.get("phase", "pilot" if m["run_id"].startswith("pilot-") else "benchmark"),
        "status": m["status"],
        "model_id": model_id,
        "seed": m["seed"],
        "gpu_name": m.get("environment", {}).get("gpu_name"),
        "bertscore_precision": ev.get("bertscore_precision"),
        "bertscore_recall": ev.get("bertscore_recall"),
        "bertscore_f1": ev.get("bertscore_f1"),
        "rouge1": ev.get("rouge1"),
        "rouge2": ev.get("rouge2"),
        "rougeL": ev.get("rougeL"),
        "response_only_loss": ev.get("response_only_loss"),
        "perplexity": ev.get("perplexity"),
        "trainable_parameters": ad.get("trainable_parameters"),
        "trainable_percentage": ad.get("trainable_percentage"),
        "adapter_size_mb": ad.get("adapter_size_mb"),
        "training_time_seconds": t_sec,
        "training_time_hours": (t_sec / 3600.0) if t_sec is not None else None,
        "tokens_per_second": tokens_per_sec,
        "peak_vram_allocated_mb": tr.get("peak_vram_allocated_mb"),
        "peak_vram_reserved_mb": tr.get("peak_vram_reserved_mb"),
        "inference_latency_ms": inf.get("latency_ms"),
        "inference_ttft_ms": inf.get("time_to_first_token_ms"),
        "inference_tokens_per_second": inf.get("tokens_per_second"),
    }

    base = base_by_model.get(model_id, {})
    for metric_key, delta_key in (
        ("bertscore_f1", "delta_bertscore_f1"),
        ("rougeL", "delta_rougeL"),
        ("response_only_loss", "delta_response_only_loss"),
        ("perplexity", "delta_perplexity"),
    ):
        val = row.get(metric_key)
        bval = base.get(metric_key)
        row[delta_key] = (val - bval) if (val is not None and bval is not None) else None
    return row


def _discover_baselines(runs_dir: str | Path) -> dict:
    baselines = {}
    for p in sorted(Path(runs_dir).rglob("eval_metrics.json")):
        if "checkpoint" in p.parts or "trainer" in p.parts:
            continue
        if not p.parent.name.startswith("base-"):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        model_id = _infer_base_model_id(p.parent.name, data)
        if not model_id:
            continue
        data = dict(data)
        data["model_id"] = model_id
        data["method"] = "base"
        data["_artifact_path"] = p.parent.as_posix()
        baselines[model_id] = data
    return baselines


def _results_csv_rows(baselines: dict, flat_rows: list[dict], cols: list[str]) -> list[dict]:
    rows = []
    for mid, b in sorted(baselines.items()):
        rows.append({
            "run_id": b["run_id"],
            "method": "base",
            "phase": "baseline",
            "status": "completed",
            "model_id": mid,
            "seed": "",
            "gpu_name": "",
            **{k: b.get(k) for k in QUALITY_FIELDS},
            "inference_latency_ms": b.get("mean_latency_ms"),
            "inference_ttft_ms": b.get("mean_ttft_ms"),
            "inference_tokens_per_second": b.get("mean_generation_tokens_per_second"),
        })
    for r in flat_rows:
        rows.append({c: r.get(c) for c in cols})
    return rows


def aggregate(
    runs_dir: str | Path = "artifacts/runs",
    out_dir: str | Path | None = "artifacts/registry",
    config_path: str | Path = "configs/benchmark.yaml",
    schema_path: str | Path = "schemas/metrics.schema.json",
    methods: str | list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Validate and aggregate benchmark runs across all or selected PEFT methods."""
    cfg = load_config(config_path) if Path(config_path).exists() else None
    planned_models = [m["id"] for m in cfg["models"]] if cfg else ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"]
    planned_seeds = [int(s) for s in cfg["seeds"]] if cfg else [1]
    selected_methods = parse_methods(methods)
    selected_set = set(selected_methods)

    baselines = _discover_baselines(runs_dir)

    records = []
    seen_completed_keys = set()
    duplicate_attempts = []
    by_model_completed = defaultdict(list)
    by_method_model_completed = defaultdict(lambda: defaultdict(list))

    for p in sorted(Path(runs_dir).rglob("metrics.json")):
        if "checkpoint" in p.parts or "trainer" in p.parts:
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        validate_metrics(m, schema_path=schema_path)
        run_method = _infer_method(m, metrics_path=p, runs_dir=runs_dir)
        if run_method not in selected_set:
            continue
        m["_artifact_path"] = p.parent.as_posix()
        m["method"] = run_method
        phase = m.get("phase", "pilot" if m["run_id"].startswith("pilot-") else "benchmark")
        m["phase"] = phase
        records.append(m)
        if m["status"] == "completed" and phase == "benchmark":
            key = (m["model"]["id"], run_method, int(m["seed"]))
            if key in seen_completed_keys:
                duplicate_attempts.append(m["run_id"])
            else:
                seen_completed_keys.add(key)
                by_model_completed[m["model"]["id"]].append(m)
                by_method_model_completed[run_method][m["model"]["id"]].append(m)

    flat_rows = [_extract_run_flat(m, baselines) for m in records]
    flat_by_id = {r["run_id"]: r for r in flat_rows}

    summary = {}
    all_fields = QUALITY_FIELDS + EFFICIENCY_FIELDS + DELTA_FIELDS
    for model_id in planned_models:
        completed_runs = by_model_completed.get(model_id, [])
        completed_seeds = sorted({int(r["seed"]) for r in completed_runs})
        missing_seeds = [s for s in planned_seeds if s not in completed_seeds]
        model_summary = {
            "completed_seeds": completed_seeds,
            "missing_seeds": missing_seeds,
            "seed_coverage_complete": len(missing_seeds) == 0,
            "baseline": baselines.get(model_id),
            "metrics": {},
        }
        for f in all_fields:
            nums = [flat_by_id[m["run_id"]][f] for m in completed_runs if flat_by_id[m["run_id"]][f] is not None]
            model_summary["metrics"][f] = _summary_stats(nums)
        summary[model_id] = model_summary

    summary_by_method = {}
    for m_name in selected_methods:
        summary_by_method[m_name] = {}
        for model_id in planned_models:
            completed_runs = by_method_model_completed[m_name].get(model_id, [])
            completed_seeds = sorted(int(r["seed"]) for r in completed_runs)
            missing_seeds = [s for s in planned_seeds if s not in completed_seeds]
            m_summary = {
                "completed_seeds": completed_seeds,
                "missing_seeds": missing_seeds,
                "seed_coverage_complete": len(missing_seeds) == 0,
                "baseline": baselines.get(model_id),
                "metrics": {},
            }
            for f in all_fields:
                nums = [flat_by_id[r["run_id"]][f] for r in completed_runs if flat_by_id[r["run_id"]][f] is not None]
                m_summary["metrics"][f] = _summary_stats(nums)
            summary_by_method[m_name][model_id] = m_summary

    split_hashes = {
        m["dataset"].get("split_manifest")
        for m in records
        if m.get("dataset", {}).get("split_manifest")
    }
    compatibility_warnings = []
    if len(split_hashes) > 1:
        compatibility_warnings.append(f"Multiple split_manifest hashes detected across runs: {sorted(split_hashes)}")
    if duplicate_attempts:
        compatibility_warnings.append(f"Duplicate completed attempts excluded from seed aggregation: {duplicate_attempts}")

    planned_triples = [(mid, meth, s) for meth in selected_methods for mid in planned_models for s in planned_seeds]
    missing_planned = [
        {"model_id": mid, "method": meth, "seed": s}
        for mid, meth, s in planned_triples
        if (mid, meth, s) not in seen_completed_keys
    ]

    cols = ["run_id", "method", "phase", "status", "model_id", "seed", "gpu_name"] + QUALITY_FIELDS + EFFICIENCY_FIELDS + DELTA_FIELDS
    csv_rows = _results_csv_rows(baselines, flat_rows, cols)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        existing_exec = {}
        runs_reg_path = out / "runs.json"
        if runs_reg_path.exists():
            for entry in json.loads(runs_reg_path.read_text(encoding="utf-8")).get("runs", []):
                existing_exec[entry.get("run_id")] = entry

        reg_entries = []
        for mid, b in sorted(baselines.items()):
            rid = b["run_id"]
            reg_entries.append({
                "run_id": rid,
                "method": "base",
                "role": "baseline",
                "model": mid,
                "seed": None,
                "attempt": 1,
                "execution_id": existing_exec.get(rid, {}).get("execution_id"),
                "status": "completed",
                "timestamps": {"measured_at": b.get("measured_at")},
                "artifact_location": b["_artifact_path"],
            })
        for m in records:
            rid = m["run_id"]
            reg_entries.append({
                "run_id": rid,
                "method": m["method"],
                "role": m["phase"],
                "model": m["model"]["id"],
                "seed": m["seed"],
                "attempt": existing_exec.get(rid, {}).get("attempt", 1),
                "execution_id": existing_exec.get(rid, {}).get("execution_id"),
                "status": m["status"],
                "timestamps": m.get("timestamps", {}),
                "artifact_location": m["_artifact_path"],
            })
        atomic_json(runs_reg_path, {"schema_version": "1.0", "updated_at": utcnow(), "runs": reg_entries})

        with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for r in csv_rows:
                w.writerow(r)

    consolidated = {
        "schema_version": "1.0",
        "generated_at": utcnow(),
        "methods": selected_methods,
        "planned_runs": len(planned_triples),
        "completed_runs": len(seen_completed_keys),
        "missing_planned_runs": missing_planned,
        "missing_or_incomplete": [
            m["run_id"] for m in records if m["status"] != "completed" and m.get("phase") == "benchmark"
        ],
        "split_manifest_hashes": sorted(split_hashes),
        "compatibility_warnings": compatibility_warnings,
        "baselines": baselines,
        "runs": records,
        "flat_runs": flat_rows,
        "aggregates": summary,
        "aggregates_by_method": summary_by_method,
        "_csv_cols": cols,
        "_csv_rows": csv_rows,
    }
    if out_dir is not None:
        to_write = {k: v for k, v in consolidated.items() if not k.startswith("_")}
        atomic_json(Path(out_dir) / "metrics.json", to_write)

    return consolidated


def _fmt(val, digits: int = 4) -> str:
    if val is None:
        return "N/A (missing)"
    if isinstance(val, int):
        return f"{val:,}"
    return f"{val:.{digits}f}"


def _fmt_mean_std(stat: dict | None, digits: int = 4) -> str:
    if not stat or stat.get("mean") is None:
        return "N/A (missing)"
    m = f"{stat['mean']:.{digits}f}"
    if stat.get("sample_std") is not None:
        return f"{m} ± {stat['sample_std']:.{digits}f} (n={stat['n']})"
    return f"{m} (n={stat['n']})"


def _generate_plots(consolidated: dict, figures_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    flat = [r for r in consolidated["flat_runs"] if r["phase"] == "benchmark" and r["status"] == "completed"]
    runs = [m for m in consolidated["runs"] if m.get("phase") == "benchmark" and m["status"] == "completed"]
    methods_present = [m for m in consolidated["methods"] if any(r["method"] == m for r in flat)]
    markers = {"Qwen/Qwen2.5-1.5B": "o", "Qwen/Qwen2.5-3B": "s"}

    # 1. BERTScore F1 vs Peak VRAM
    pts_vram = [r for r in flat if r.get("bertscore_f1") is not None and r.get("peak_vram_allocated_mb") is not None]
    if pts_vram:
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for r in pts_vram:
            m = r["method"]
            mid = r["model_id"]
            ax.scatter(
                r["peak_vram_allocated_mb"] / 1024.0,
                r["bertscore_f1"],
                color=METHOD_COLORS.get(m, "#333333"),
                marker=markers.get(mid, "o"),
                s=85,
                label=f"{format_method_label(m)} ({mid.split('-')[-1]})",
            )
            ax.annotate(
                f"{format_method_label(m)} {mid.split('-')[-1]}",
                (r["peak_vram_allocated_mb"] / 1024.0, r["bertscore_f1"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.5,
            )
        ax.set_title("Test BERTScore F1 vs Peak Allocated Training VRAM (Tesla T4)")
        ax.set_xlabel("Peak Allocated GPU Memory (GiB)")
        ax.set_ylabel("Held-Out Test BERTScore F1")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p1 = figures_dir / "bertscore_vs_peak_vram.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1.name)

    # 2. BERTScore F1 vs Training Hours
    pts_time = [r for r in flat if r.get("bertscore_f1") is not None and r.get("training_time_hours") is not None]
    if pts_time:
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for r in pts_time:
            m = r["method"]
            mid = r["model_id"]
            ax.scatter(
                r["training_time_hours"],
                r["bertscore_f1"],
                color=METHOD_COLORS.get(m, "#333333"),
                marker=markers.get(mid, "o"),
                s=85,
            )
            ax.annotate(
                f"{format_method_label(m)} {mid.split('-')[-1]}",
                (r["training_time_hours"], r["bertscore_f1"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.5,
            )
        ax.set_title("Test BERTScore F1 vs Training Wall-Clock Time")
        ax.set_xlabel("Training Wall-Clock Time (Hours)")
        ax.set_ylabel("Held-Out Test BERTScore F1")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p2 = figures_dir / "bertscore_vs_training_hours.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2.name)

    # 3. Quality Improvement vs Trainable Parameters (log x-axis)
    pts_delta = [r for r in flat if r.get("delta_bertscore_f1") is not None and r.get("trainable_parameters")]
    if pts_delta:
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for r in pts_delta:
            m = r["method"]
            mid = r["model_id"]
            ax.scatter(
                r["trainable_parameters"],
                r["delta_rougeL"] if r.get("delta_rougeL") is not None else r["delta_bertscore_f1"],
                color=METHOD_COLORS.get(m, "#333333"),
                marker=markers.get(mid, "o"),
                s=85,
            )
            ax.annotate(
                f"{format_method_label(m)} {mid.split('-')[-1]}",
                (r["trainable_parameters"], r["delta_rougeL"] if r.get("delta_rougeL") is not None else r["delta_bertscore_f1"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.5,
            )
        ax.set_xscale("log")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title("ROUGE-L Gain Over Untuned Base vs Trainable Parameters")
        ax.set_xlabel("Trainable Parameters (Log Scale)")
        ax.set_ylabel("Δ ROUGE-L (Adapter − Untuned Base)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p3 = figures_dir / "delta_quality_vs_trainable_params.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated.append(p3.name)

    # 4. Paired 1.5B vs 3B Method Comparison
    if methods_present:
        metrics_to_plot = [
            ("bertscore_f1", "BERTScore F1"),
            ("rougeL", "ROUGE-L"),
            ("perplexity", "Test Perplexity (↓)"),
            ("training_time_hours", "Train Time (h)"),
            ("peak_vram_allocated_mb", "Peak Alloc VRAM (GiB)"),
            ("adapter_size_mb", "Adapter Size (MB)"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
        axes = axes.ravel()
        by_mm = consolidated["aggregates_by_method"]
        xs = list(range(len(methods_present)))
        w = 0.36
        for idx, (field, title) in enumerate(metrics_to_plot):
            ax = axes[idx]
            vals_15, vals_3 = [], []
            for m_name in methods_present:
                v15 = by_mm.get(m_name, {}).get("Qwen/Qwen2.5-1.5B", {}).get("metrics", {}).get(field, {}).get("mean")
                v3 = by_mm.get(m_name, {}).get("Qwen/Qwen2.5-3B", {}).get("metrics", {}).get(field, {}).get("mean")
                if field == "peak_vram_allocated_mb":
                    v15 = (v15 / 1024.0) if v15 is not None else 0.0
                    v3 = (v3 / 1024.0) if v3 is not None else 0.0
                vals_15.append(v15 or 0.0)
                vals_3.append(v3 or 0.0)
            ax.bar([x - w / 2 for x in xs], vals_15, width=w, color="#0B5394", alpha=0.85, label="1.5B")
            ax.bar([x + w / 2 for x in xs], vals_3, width=w, color="#08736A", alpha=0.85, label="3B")
            ax.set_xticks(xs)
            ax.set_xticklabels([format_method_label(m) for m in methods_present], rotation=18, ha="right", fontsize=8)
            ax.set_title(title, fontsize=10)
            ax.grid(True, axis="y", alpha=0.3)
            if idx == 0:
                ax.legend(fontsize=8)
        fig.suptitle("PEFT Methods Across Qwen2.5-1.5B vs Qwen2.5-3B", fontsize=12)
        fig.tight_layout()
        p4 = figures_dir / "paired_15b_vs_3b_metrics.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        generated.append(p4.name)

    # 5. Training & Validation Loss Curves
    runs_with_curves = [m for m in runs if m.get("training", {}).get("train_loss")]
    if runs_with_curves:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
        for m in runs_with_curves:
            meth = m["method"]
            mid = m["model"]["id"]
            c = METHOD_COLORS.get(meth, "#333333")
            ls = "-" if "3B" in mid else "--"
            lbl = f"{format_method_label(meth)} {mid.split('-')[-1]}"
            pts = [x for x in m["training"].get("train_loss", []) if isinstance(x, dict)]
            if pts:
                ax1.plot([x["step"] for x in pts], [x["loss"] for x in pts], color=c, linestyle=ls, alpha=0.85, label=lbl)
            vpts = [x for x in m["training"].get("response_only_validation_loss", []) if isinstance(x, dict)]
            if vpts:
                ax2.plot([x["step"] for x in vpts], [x["loss"] for x in vpts], marker="o", color=c, linestyle=ls, alpha=0.85, label=lbl)
        ax1.set_title("Response-Only Training Loss")
        ax1.set_xlabel("Optimizer Step")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7, ncol=2)
        ax2.set_title("Response-Only Validation Loss (Per Epoch)")
        ax2.set_xlabel("Optimizer Step")
        ax2.set_ylabel("Validation Loss")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        p5 = figures_dir / "training_curves.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        generated.append(p5.name)

    return generated


def _token_f1(ref: str, pred: str) -> float:
    rt = ref.lower().split()
    pt = pred.lower().split()
    if not rt or not pt:
        return 0.0
    rc, pc = Counter(rt), Counter(pt)
    overlap = sum(min(rc[w], pc[w]) for w in rc)
    if overlap == 0:
        return 0.0
    p = overlap / len(pt)
    r = overlap / len(rt)
    return 2 * p * r / (p + r)


def _build_qualitative_section(runs_dir: str | Path, consolidated: dict) -> list[str]:
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        score_fn = lambda ref, pred: scorer.score(ref, pred)["rougeL"].fmeasure
        metric_name = "ROUGE-L"
    except ImportError:
        score_fn = _token_f1
        metric_name = "Token-F1"

    runs_dir = Path(runs_dir)
    baselines = consolidated.get("baselines", {})
    b15_dir = baselines.get("Qwen/Qwen2.5-1.5B", {}).get("_artifact_path")
    b3_dir = baselines.get("Qwen/Qwen2.5-3B", {}).get("_artifact_path")
    base_15_p = (Path(b15_dir) / "predictions.jsonl") if b15_dir else (runs_dir / "base" / "base-qwen25-15b" / "predictions.jsonl")
    base_3_p = (Path(b3_dir) / "predictions.jsonl") if b3_dir else (runs_dir / "base" / "base-qwen25-3b" / "predictions.jsonl")

    completed_15 = [
        m for m in consolidated["runs"]
        if m.get("phase") == "benchmark" and m["status"] == "completed" and m["model"]["id"] == "Qwen/Qwen2.5-1.5B"
        and (Path(m["_artifact_path"]) / "predictions.jsonl").exists()
    ]
    completed_3 = [
        m for m in consolidated["runs"]
        if m.get("phase") == "benchmark" and m["status"] == "completed" and m["model"]["id"] == "Qwen/Qwen2.5-3B"
        and (Path(m["_artifact_path"]) / "predictions.jsonl").exists()
    ]
    if not (base_15_p.exists() and base_3_p.exists() and completed_15 and completed_3):
        return ["Qualitative comparison requires saved `predictions.jsonl` from untuned baselines and completed 1.5B/3B adapter runs."]

    # Prefer QLoRA when available for deterministic comparison, else first completed run
    pick_15 = next((m for m in completed_15 if m["method"] == "qlora"), completed_15[0])
    pick_3 = next((m for m in completed_3 if m["method"] == "qlora"), completed_3[0])

    def load_rows(path: Path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    b15 = load_rows(base_15_p)
    b3 = load_rows(base_3_p)
    q15 = load_rows(Path(pick_15["_artifact_path"]) / "predictions.jsonl")
    q3 = load_rows(Path(pick_3["_artifact_path"]) / "predictions.jsonl")

    n = min(len(b15), len(b3), len(q15), len(q3))
    scored = []
    for i in range(n):
        ref = q3[i]["reference"]
        sb3 = score_fn(ref, b3[i]["prediction"])
        sq3 = score_fn(ref, q3[i]["prediction"])
        scored.append({
            "idx": i,
            "instruction": q3[i]["instruction"],
            "reference": ref,
            "base_15b": b15[i]["prediction"],
            "m_15b": q15[i]["prediction"],
            "base_3b": b3[i]["prediction"],
            "m_3b": q3[i]["prediction"],
            "gain_3b": sq3 - sb3,
            "m_3b_score": sq3,
        })

    best_gains = sorted(scored, key=lambda x: (-x["gain_3b"], x["idx"]))[:2]
    failures = sorted(scored, key=lambda x: (x["m_3b_score"], x["idx"]))[:2]
    mid_case = sorted(scored, key=lambda x: abs(x["m_3b_score"] - 0.30))[0]

    m15_tag = format_method_label(pick_15["method"])
    m3_tag = format_method_label(pick_3["method"])
    lines = [
        f"Selection procedure: Deterministic ranking by {metric_name} over {n} aligned held-out test predictions comparing `{pick_15['run_id']}` and `{pick_3['run_id']}` against `base-qwen25-15b` and `base-qwen25-3b`: top 2 improvements, 1 median case (~0.30 {metric_name}), and 2 lowest-scoring failure cases.",
        "",
    ]
    for tag, item in (
        ("Success (largest 3B improvement)", best_gains[0]),
        ("Success (2nd largest 3B improvement)", best_gains[1]),
        ("Median case", mid_case),
        (f"Failure case 1 (lowest 3B {metric_name})", failures[0]),
        (f"Failure case 2 (2nd lowest 3B {metric_name})", failures[1]),
    ):
        def clip(s: str, lim: int = 220) -> str:
            s = s.replace("\n", " ").strip()
            return s if len(s) <= lim else s[:lim] + "..."

        lines.extend([
            f"### {tag} — Test Index `{item['idx']}`",
            f"- **Instruction**: {clip(item['instruction'])}",
            f"- **Reference**: {clip(item['reference'])}",
            f"- **Base 1.5B**: {clip(item['base_15b'])}",
            f"- **{m15_tag} 1.5B ({pick_15['run_id']})**: {clip(item['m_15b'])}",
            f"- **Base 3B**: {clip(item['base_3b'])}",
            f"- **{m3_tag} 3B ({pick_3['run_id']})**: {clip(item['m_3b'])}",
            "",
        ])
    return lines


def build_report(
    runs_dir: str | Path = "artifacts/runs",
    registry_dir: str | Path | None = "artifacts/registry",
    reports_dir: str | Path = "artifacts/reports",
    config_path: str | Path = "configs/benchmark.yaml",
    schema_path: str | Path = "schemas/metrics.schema.json",
    methods: str | list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Generate consolidated tables, figures, and Markdown benchmark report."""
    selected_methods = parse_methods(methods)
    consolidated = aggregate(
        runs_dir=runs_dir,
        out_dir=registry_dir,
        config_path=config_path,
        schema_path=schema_path,
        methods=selected_methods,
    )
    rep_dir = Path(reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = rep_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures = _generate_plots(consolidated, rep_dir / "figures")

    csv_cols = consolidated.pop("_csv_cols")
    csv_rows = consolidated.pop("_csv_rows")
    atomic_json(rep_dir / "results.json", consolidated)
    with (rep_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, lineterminator="\n")
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)

    with (tables_dir / "summary_aggregates.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["method", "model_id", "metric", "n", "mean", "sample_std"]
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for m_name, model_map in consolidated.get("aggregates_by_method", {}).items():
            for mid, mdata in model_map.items():
                for metric_name, stat in mdata["metrics"].items():
                    w.writerow({"method": m_name, "model_id": mid, "metric": metric_name, **stat})

    aggs = consolidated["aggregates"]
    baselines = consolidated["baselines"]
    records = consolidated["runs"]
    flat_by_id = {r["run_id"]: r for r in consolidated["flat_runs"]}
    title_method = format_method_label(selected_methods[0]) if len(selected_methods) == 1 else "PEFT"

    recorded_bench = {
        (m["model"]["id"], m["method"], int(m["seed"]))
        for m in records
        if m.get("phase") == "benchmark"
    }
    unstarted_count = sum(
        1 for mp in consolidated["missing_planned_runs"]
        if (mp["model_id"], mp["method"], int(mp["seed"])) not in recorded_bench
    )
    cfg = load_config(config_path) if Path(config_path).exists() else None
    configured_seeds = [int(s) for s in cfg["seeds"]] if cfg else [1]
    planned_seeds_count = len(configured_seeds)

    lines = [
        f"# {title_method} Benchmark Report: Qwen2.5-1.5B vs Qwen2.5-3B on Dolly 15K",
        "",
        f"_Generated at {consolidated['generated_at']} from validated run artifacts._",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Methods Covered**: `{', '.join(selected_methods)}` on `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B` (base checkpoints) with `databricks/databricks-dolly-15k` (80/10/10 split; configured seeds: `{configured_seeds}`).",
        f"- **Run Status**: Planned benchmark runs: **{consolidated['planned_runs']}**; completed: **{consolidated['completed_runs']}**; active/incomplete/failed: **{len(consolidated['missing_or_incomplete'])}**; unstarted: **{unstarted_count}**.",
    ]
    if consolidated["compatibility_warnings"]:
        lines.append(f"- **Compatibility Warnings**: {'; '.join(consolidated['compatibility_warnings'])}")

    for m_name, model_map in consolidated.get("aggregates_by_method", {}).items():
        for mid in ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"):
            st = model_map.get(mid, {})
            bs = st.get("metrics", {}).get("bertscore_f1", {})
            rl = st.get("metrics", {}).get("rougeL", {})
            dbs = st.get("metrics", {}).get("delta_bertscore_f1", {})
            n_done = len(st.get("completed_seeds", []))
            cov = (
                f"complete ({n_done}/{planned_seeds_count})"
                if st.get("seed_coverage_complete")
                else f"incomplete ({n_done}/{planned_seeds_count}; missing seeds {st.get('missing_seeds')})"
            )
            lines.append(
                f"- **{mid} (`{m_name}`)** [{cov}]: BERTScore F1 = {_fmt_mean_std(bs)}, "
                f"ΔBERTScore F1 vs base = {_fmt_mean_std(dbs)}, ROUGE-L = {_fmt_mean_std(rl)}."
            )

    lines += [
        "",
        "## 2. Generation Quality (Held-Out Test Set, n=1,501)",
        "",
        "| Run ID | Method | Model | Seed | BERTScore F1 | ΔBERTScore F1 | ROUGE-L | ΔROUGE-L | ROUGE-1 | ROUGE-2 | Response Loss | Perplexity |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, b in sorted(baselines.items()):
        lines.append(
            f"| {b['run_id']} | base | {mid} | base | {_fmt(b.get('bertscore_f1'))} | — | {_fmt(b.get('rougeL'))} | — | "
            f"{_fmt(b.get('rouge1'))} | {_fmt(b.get('rouge2'))} | {_fmt(b.get('response_only_loss'))} | {_fmt(b.get('perplexity'))} |"
        )
    for m in records:
        if m["phase"] != "benchmark":
            continue
        r = flat_by_id[m["run_id"]]
        lines.append(
            f"| {r['run_id']} | {r['method']} | {r['model_id']} | {r['seed']} | {_fmt(r['bertscore_f1'])} | {_fmt(r['delta_bertscore_f1'])} | "
            f"{_fmt(r['rougeL'])} | {_fmt(r['delta_rougeL'])} | {_fmt(r['rouge1'])} | {_fmt(r['rouge2'])} | "
            f"{_fmt(r['response_only_loss'])} | {_fmt(r['perplexity'])} |"
        )

    lines += [
        "",
        "## 3. Resource Efficiency & Training Behavior",
        "",
        "| Run ID | Method | Model | Trainable Params | Trainable % | Adapter Size (MB) | Peak Alloc VRAM (MB) | Peak Reserved VRAM (MB) | Train Time (h) | Train tok/s | Inf Latency (ms) | TTFT (ms) | Inf tok/s |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mid, b in sorted(baselines.items()):
        lines.append(
            f"| {b['run_id']} | base | {mid} | 0 | 0.000% | 0.00 | — | — | — | — | "
            f"{_fmt(b.get('mean_latency_ms'), 1)} | {_fmt(b.get('mean_ttft_ms'), 1)} | {_fmt(b.get('mean_generation_tokens_per_second'), 2)} |"
        )
    for m in records:
        if m["phase"] != "benchmark":
            continue
        r = flat_by_id[m["run_id"]]
        lines.append(
            f"| {r['run_id']} | {r['method']} | {r['model_id']} | {_fmt(r['trainable_parameters'])} | {_fmt(r['trainable_percentage'], 3)}% | "
            f"{_fmt(r['adapter_size_mb'], 2)} | {_fmt(r['peak_vram_allocated_mb'], 1)} | {_fmt(r['peak_vram_reserved_mb'], 1)} | "
            f"{_fmt(r['training_time_hours'], 2)} | {_fmt(r['tokens_per_second'], 1)} | "
            f"{_fmt(r['inference_latency_ms'], 1)} | {_fmt(r['inference_ttft_ms'], 1)} | {_fmt(r['inference_tokens_per_second'], 2)} |"
        )

    lines += ["", "## 4. Visual Analysis", ""]
    if figures:
        for fn in figures:
            lines.append(f"![{fn}](figures/{fn})")
            lines.append("")
    else:
        lines.append("No benchmark figures generated yet because completed benchmark runs are absent.")

    lines += ["", "## 5. Qualitative Analysis", ""] + _build_qualitative_section(runs_dir, consolidated)

    lines += ["", "## 6. Conclusion", ""]
    if consolidated["completed_runs"] == consolidated["planned_runs"] and consolidated["planned_runs"] > 0:
        m15 = aggs["Qwen/Qwen2.5-1.5B"]["metrics"]
        m3 = aggs["Qwen/Qwen2.5-3B"]["metrics"]
        lines += [
            f"- **Coverage**: All **{consolidated['completed_runs']}/{consolidated['planned_runs']}** planned runs across `{', '.join(selected_methods)}` completed.",
            f"- **1.5B Aggregate ({title_method})**: BERTScore F1 = {_fmt_mean_std(m15['bertscore_f1'])}, ROUGE-L = {_fmt_mean_std(m15['rougeL'])}, Perplexity = {_fmt_mean_std(m15['perplexity'])}.",
            f"- **3B Aggregate ({title_method})**: BERTScore F1 = {_fmt_mean_std(m3['bertscore_f1'])}, ROUGE-L = {_fmt_mean_std(m3['rougeL'])}, Perplexity = {_fmt_mean_std(m3['perplexity'])}.",
        ]
    else:
        lines.append(
            f"Benchmark incomplete ({consolidated['completed_runs']}/{consolidated['planned_runs']} planned runs completed)."
        )

    lines += [
        "",
        "## 7. Reproducibility Appendix",
        "",
        f"- **Configuration**: `{config_path}`",
        "- **Prompt template**: `configs/prompt_template.txt`",
        f"- **Schema**: `{schema_path}` (version `1.0`)",
        f"- **Split manifest hashes**: `{consolidated['split_manifest_hashes']}`",
        "- **CLI**: `peft-bench run [--methods all|lora|qlora|ia3|adalora|prompt_tuning]`",
    ]

    (rep_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return consolidated
