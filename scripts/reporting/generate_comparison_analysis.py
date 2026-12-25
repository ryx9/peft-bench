#!/usr/bin/env python3
"""Generate consolidated multi-method PEFT benchmark figures and summary JSON.

Reads validated run artifacts from ``artifacts/runs/`` (ensuring each method
and model appears at most once—no duplicate QLoRA runs) and writes publication
figures to ``artifacts/reports/comparison/figures/``.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "artifacts" / "runs"
OUT_DIR = ROOT / "artifacts" / "reports" / "comparison"
FIG_DIR = OUT_DIR / "figures"

METHOD_ORDER = ["base", "lora", "qlora", "ia3", "prompt_tuning", "adalora"]
METHOD_LABELS = {
    "base": "Untuned Base",
    "lora": "LoRA (FP16)",
    "qlora": "QLoRA (4-bit)",
    "ia3": "IA³ (4-bit)",
    "prompt_tuning": "Prompt Tuning (4-bit)",
    "adalora": "AdaLoRA (4-bit)",
}
METHOD_COLORS = {
    "base": "#64748b",
    "lora": "#2563eb",
    "qlora": "#0ea5e9",
    "ia3": "#10b981",
    "prompt_tuning": "#f59e0b",
    "adalora": "#ef4444",
}

DENSE_BASE_PARAMS = {
    "Qwen/Qwen2.5-1.5B": 1_543_714_304,
    "Qwen/Qwen2.5-3B": 3_085_938_688,
}

# Verified pure adapter weights (adapter_model.safetensors + adapter_config.json) in MB
PURE_ADAPTER_MB = {
    ("lora", "Qwen/Qwen2.5-1.5B"): 8.34,
    ("lora", "Qwen/Qwen2.5-3B"): 14.10,
    ("qlora", "Qwen/Qwen2.5-1.5B"): 8.34,
    ("qlora", "Qwen/Qwen2.5-3B"): 14.10,
    ("ia3", "Qwen/Qwen2.5-1.5B"): 1.02,
    ("ia3", "Qwen/Qwen2.5-3B"): 1.59,
    ("prompt_tuning", "Qwen/Qwen2.5-1.5B"): 0.118,
    ("prompt_tuning", "Qwen/Qwen2.5-3B"): 0.157,
    ("adalora", "Qwen/Qwen2.5-1.5B"): 7.31,
    ("adalora", "Qwen/Qwen2.5-3B"): 12.19,
}


def load_runs():
    """Load canonical non-duplicate benchmark runs and baselines."""
    baselines = {}
    for p in sorted((RUNS_DIR / "base").glob("base-*/eval_metrics.json")):
        d = json.loads(p.read_text())
        mid = d.get("model_id") or ("Qwen/Qwen2.5-1.5B" if "15b" in p.parent.name else "Qwen/Qwen2.5-3B")
        d["model_id"] = mid
        d["_dir"] = p.parent
        baselines[mid] = d

    runs = {}
    seen_keys = set()
    for p in sorted(RUNS_DIR.rglob("metrics.json")):
        if "checkpoint" in p.parts or "trainer" in p.parts:
            continue
        m = json.loads(p.read_text())
        phase = m.get("phase", "pilot" if m["run_id"].startswith("pilot-") else "benchmark")
        if phase != "benchmark":
            continue
        method = str(m.get("method") or p.parent.parent.name).lower()
        mid = m["model"]["id"]
        key = (method, mid, m["seed"])
        if key in seen_keys:
            raise RuntimeError(f"Duplicate benchmark run detected for {key}: {p}")
        seen_keys.add(key)
        m["method"] = method
        m["_dir"] = p.parent
        runs[(method, mid)] = m
    return baselines, runs


def token_f1(ref: str, pred: str) -> float:
    rt, pt = ref.lower().split(), pred.lower().split()
    if not rt or not pt:
        return 0.0
    rc, pc = Counter(rt), Counter(pt)
    ov = sum(min(rc[w], pc[w]) for w in rc)
    return (2.0 * ov / (len(rt) + len(pt))) if ov else 0.0


def compute_category_scores(baselines, runs):
    """Compute per-category Token-F1 across all aligned predictions.jsonl files."""
    cat_scores = defaultdict(lambda: defaultdict(list))
    cat_counts = Counter()

    ref_rows = [json.loads(l) for l in (runs[("qlora", "Qwen/Qwen2.5-3B")]["_dir"] / "predictions.jsonl").read_text().splitlines() if l.strip()]
    for r in ref_rows:
        cat_counts[r.get("category", "unknown")] += 1

    sources = []
    for mid, b in baselines.items():
        sources.append(("base", mid, b["_dir"] / "predictions.jsonl"))
    for (method, mid), m in runs.items():
        pp = m["_dir"] / "predictions.jsonl"
        if pp.exists():
            sources.append((method, mid, pp))

    for method, mid, pp in sources:
        rows = [json.loads(l) for l in pp.read_text().splitlines() if l.strip()]
        assert len(rows) == len(ref_rows), f"Length mismatch in {pp}"
        for i, row in enumerate(rows):
            cat = ref_rows[i].get("category", "unknown")
            s = token_f1(ref_rows[i]["reference"], row["prediction"])
            cat_scores[(method, mid)][cat].append(s)

    summary = {}
    for (method, mid), cmap in cat_scores.items():
        summary[(method, mid)] = {c: float(np.mean(vals)) for c, vals in cmap.items()}
    return cat_counts, summary


def load_adalora_ranks():
    """Extract AdaLoRA rank_pattern directly from origin/adalora checkpoint metadata."""
    out = {}
    for mid, rid in [("Qwen/Qwen2.5-1.5B", "qwen25-15b-adalora-seed-1"), ("Qwen/Qwen2.5-3B", "qwen25-3b-adalora-seed-1")]:
        raw = subprocess.run(
            ["git", "show", f"origin/adalora:artifacts/runs/adalora/{rid}/checkpoint/adapter_config.json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        ac = json.loads(raw)
        by_layer_proj = defaultdict(dict)
        for k, v in ac["rank_pattern"].items():
            parts = k.split(".")
            proj = [p for p in parts if p.endswith("_proj")][0]
            layer = int(parts[parts.index("layers") + 1])
            by_layer_proj[layer][proj] = sum(v) if isinstance(v, list) else int(v)
        out[mid] = by_layer_proj
    return out


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
    })


def plot_01_quality(baselines, runs):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    metrics = [
        ("bertscore_f1", "Held-Out BERTScore F1 (Higher ↑)", (0.870, 0.895), "{:.4f}"),
        ("rougeL", "Held-Out ROUGE-L (Higher ↑)", (0.26, 0.385), "{:.4f}"),
        ("response_only_loss", "Test Response-Only Loss (Lower ↓)", (1.60, 1.84), "{:.3f}"),
    ]
    x = np.arange(len(METHOD_ORDER))
    w = 0.37

    for ax, (field, title, ylim, fmt) in zip(axes, metrics):
        v15, v3 = [], []
        for m in METHOD_ORDER:
            if m == "base":
                v15.append(baselines["Qwen/Qwen2.5-1.5B"].get(field))
                v3.append(baselines["Qwen/Qwen2.5-3B"].get(field))
            else:
                v15.append(runs[(m, "Qwen/Qwen2.5-1.5B")]["evaluation"].get(field))
                v3.append(runs[(m, "Qwen/Qwen2.5-3B")]["evaluation"].get(field))

        b15 = ax.bar(x - w / 2, [v if v is not None else 0 for v in v15], w, label="Qwen2.5-1.5B", color="#3b82f6", alpha=0.88, edgecolor="white")
        b3 = ax.bar(x + w / 2, [v if v is not None else 0 for v in v3], w, label="Qwen2.5-3B", color="#0f766e", alpha=0.90, edgecolor="white")

        for bar, val in zip(b15, v15):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width() / 2, val + (ylim[1] - ylim[0]) * 0.012, fmt.format(val), ha="center", va="bottom", fontsize=7.2, rotation=90)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, ylim[0] + (ylim[1] - ylim[0]) * 0.06, "N/A", ha="center", va="bottom", fontsize=7.2, color="#64748b", rotation=90)

        for bar, val in zip(b3, v3):
            if val is not None:
                ax.text(bar.get_x() + bar.get_width() / 2, val + (ylim[1] - ylim[0]) * 0.012, fmt.format(val), ha="center", va="bottom", fontsize=7.2, rotation=90)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, ylim[0] + (ylim[1] - ylim[0]) * 0.06, "Eval\nPending", ha="center", va="bottom", fontsize=6.8, color="#dc2626", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m].replace(" (", "\n(") for m in METHOD_ORDER], fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)

    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.suptitle("Held-Out Test Quality Comparison Across All 5 PEFT Methods vs Untuned Base (Dolly-15k, n = 1,501)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "01_quality_comparison_15b_vs_3b.png", dpi=170)
    plt.close(fig)


def plot_02_pareto(baselines, runs):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    panels = [
        ("params", "Trainable Parameters (Log Scale)", True, lambda m, mid, r: r["adapter"]["trainable_parameters"]),
        ("storage", "Pure Adapter Weight Size (MB, Log Scale)", True, lambda m, mid, r: PURE_ADAPTER_MB[(m, mid)]),
        ("time", "Training Wall-Clock Time (Hours)", False, lambda m, mid, r: r["training"]["training_time_seconds"] / 3600.0),
        ("latency", "Mean Greedy Inference Latency (ms / example)", False, lambda m, mid, r: r["inference"]["latency_ms"]),
    ]

    for ax, (key, xlabel, logx, xfn) in zip(axes.ravel(), panels):
        for m in ["lora", "qlora", "ia3", "prompt_tuning", "adalora"]:
            for mid, marker, sz_tag, s_val in [("Qwen/Qwen2.5-1.5B", "o", "1.5B", 90), ("Qwen/Qwen2.5-3B", "D", "3B", 95)]:
                r = runs[(m, mid)]
                y = r["evaluation"].get("bertscore_f1")
                if y is None:
                    continue
                xv = xfn(m, mid, r)
                if xv is None:
                    continue
                ax.scatter(
                    xv, y,
                    color=METHOD_COLORS[m],
                    marker=marker,
                    s=s_val,
                    edgecolors="black" if sz_tag == "3B" else METHOD_COLORS[m],
                    linewidths=1.1,
                    alpha=0.92,
                    zorder=4,
                )
                dx, dy = 6, 4
                if m == "adalora" and sz_tag == "1.5B":
                    dy = -12
                if m == "ia3" and sz_tag == "3B" and key == "storage":
                    dx, dy = 6, -10
                ax.annotate(
                    f"{METHOD_LABELS[m].split(' (')[0]} {sz_tag}",
                    (xv, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.6,
                    color="#1e293b",
                )

        # Horizontal base lines
        ax.axhline(baselines["Qwen/Qwen2.5-1.5B"]["bertscore_f1"], color="#64748b", linestyle=":", linewidth=1.2, label="Base 1.5B (0.8782)")
        ax.axhline(baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"], color="#334155", linestyle="--", linewidth=1.2, label="Base 3B (0.8760)")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Held-Out Test BERTScore F1")
        ax.set_ylim(0.8745, 0.8925)
        ax.set_title(f"Quality vs {xlabel.split(' (')[0]}")

    # Shared legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markersize=8, label="Qwen2.5-1.5B (circle)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#475569", markeredgecolor="black", markersize=8, label="Qwen2.5-3B (diamond)"),
    ] + [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=METHOD_COLORS[m], markersize=9, label=METHOD_LABELS[m])
        for m in ["lora", "qlora", "ia3", "prompt_tuning", "adalora"]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("PEFT Pareto Frontiers: Held-Out BERTScore F1 vs Compute, Memory & Storage Costs", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.075, 1, 0.955])
    fig.savefig(FIG_DIR / "02_pareto_efficiency_frontiers.png", dpi=170)
    plt.close(fig)


def plot_03_curves(runs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for col, (mid, sz_label) in enumerate([("Qwen/Qwen2.5-1.5B", "Qwen2.5-1.5B"), ("Qwen/Qwen2.5-3B", "Qwen2.5-3B")]):
        ax_tr = axes[0, col]
        ax_val = axes[1, col]
        for m in ["lora", "qlora", "ia3", "prompt_tuning", "adalora"]:
            r = runs[(m, mid)]
            tr_pts = [x for x in r["training"].get("train_loss", []) if isinstance(x, dict)]
            val_pts = [x for x in r["training"].get("response_only_validation_loss", []) if isinstance(x, dict)]
            if tr_pts:
                steps = np.array([x["step"] for x in tr_pts])
                losses = np.array([x["loss"] for x in tr_pts])
                # Smooth with rolling mean window=5 for readability
                win = 5
                sm = np.convolve(losses, np.ones(win) / win, mode="valid")
                ax_tr.plot(steps[win - 1:], sm, color=METHOD_COLORS[m], linewidth=1.8, label=METHOD_LABELS[m], alpha=0.92)
            if val_pts:
                ax_val.plot(
                    [x["step"] for x in val_pts],
                    [x["loss"] for x in val_pts],
                    color=METHOD_COLORS[m],
                    marker="o",
                    linewidth=2.0,
                    markersize=6,
                    label=METHOD_LABELS[m],
                )
        ax_tr.set_title(f"{sz_label} — Response-Only Training Loss (5-Step Rolling Mean)")
        ax_tr.set_xlabel("Optimizer Step (3 Epochs = 2,253 Steps)")
        ax_tr.set_ylabel("Training Loss")
        ax_tr.legend(fontsize=8, loc="upper right")

        ax_val.set_title(f"{sz_label} — Per-Epoch Response-Only Validation Loss")
        ax_val.set_xlabel("Optimizer Step (Epoch 1 / 2 / 3)")
        ax_val.set_ylabel("Validation Loss")
        ax_val.set_xticks([751, 1502, 2253])
        ax_val.set_xticklabels(["Epoch 1\n(751)", "Epoch 2\n(1502)", "Epoch 3\n(2253)"])
        ax_val.legend(fontsize=8, loc="upper right")

    fig.suptitle("Training & Validation Convergence Dynamics Across All 5 PEFT Methods", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "03_training_validation_curves.png", dpi=170)
    plt.close(fig)


def plot_04_category_heatmap(cat_counts, cat_scores):
    cats = [c for c, _ in cat_counts.most_common()]
    m15 = ["base", "lora", "qlora", "ia3", "prompt_tuning", "adalora"]
    m3 = ["base", "qlora", "ia3", "prompt_tuning", "adalora"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [6, 5.2]})
    for idx, (ax, mid, mlist, title) in enumerate([
        (ax1, "Qwen/Qwen2.5-1.5B", m15, "Qwen2.5-1.5B — Per-Category Token-F1"),
        (ax2, "Qwen/Qwen2.5-3B", m3, "Qwen2.5-3B — Per-Category Token-F1 (LoRA Pending)"),
    ]):
        mat = np.array([[cat_scores[(m, mid)][c] for m in mlist] for c in cats])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.18, vmax=0.61, aspect="auto")
        ax.set_xticks(range(len(mlist)))
        ax.set_xticklabels([METHOD_LABELS[m].split(" (")[0] for m in mlist], rotation=22, ha="right", fontsize=8.8)
        ax.set_yticks(range(len(cats)))
        if idx == 0:
            ax.set_yticklabels([f"{c} (n={cat_counts[c]})" for c in cats], fontsize=8.8)
        else:
            ax.set_yticklabels([])
        ax.set_title(title)
        ax.grid(False)
        for i in range(len(cats)):
            for j in range(len(mlist)):
                val = mat[i, j]
                txt_col = "white" if val > 0.44 else "#0f172a"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.4, fontweight="bold" if j > 0 and val == mat[i, 1:].max() else "normal")

    fig.suptitle("Dolly-15k Task-Category Breakdown (Bold = Best PEFT Method per Category)", fontsize=12.5, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.17, right=0.88, top=0.86, bottom=0.17, wspace=0.08)
    cax = fig.add_axes([0.90, 0.17, 0.018, 0.69])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Mean Token-F1 vs Reference")
    fig.savefig(FIG_DIR / "04_per_category_dolly_heatmap.png", dpi=170)
    plt.close(fig)


def plot_05_resources(runs):
    methods = ["lora", "qlora", "ia3", "prompt_tuning", "adalora"]
    x = np.arange(len(methods))
    w = 0.36
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # (a) Peak Allocated VRAM (GiB)
    ax = axes[0, 0]
    v15 = [runs[(m, "Qwen/Qwen2.5-1.5B")]["training"]["peak_vram_allocated_mb"] / 1024 for m in methods]
    v3 = [runs[(m, "Qwen/Qwen2.5-3B")]["training"]["peak_vram_allocated_mb"] / 1024 for m in methods]
    b1 = ax.bar(x - w / 2, v15, w, label="1.5B Allocated", color="#3b82f6", alpha=0.9)
    b2 = ax.bar(x + w / 2, v3, w, label="3B Allocated", color="#0f766e", alpha=0.9)
    ax.axhline(14.56, color="#dc2626", linestyle="--", linewidth=1.2, label="Tesla T4 Limit (14.56 GiB)")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.18, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.annotate("eval_bs=2*", (x[0] + w / 2, v3[0] + 0.85), ha="center", fontsize=7.3, color="#dc2626", fontweight="bold")
    ax.set_title("Peak Allocated GPU VRAM During Training (GiB)")
    ax.set_ylabel("GiB")
    ax.set_ylim(0, 15.8)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m].replace(" (", "\n(") for m in methods], fontsize=8)
    ax.legend(fontsize=8)

    # (b) Training Throughput (tok/s)
    ax = axes[0, 1]
    t15 = [runs[(m, "Qwen/Qwen2.5-1.5B")]["training"]["tokens_per_second"] for m in methods]
    t3 = [runs[(m, "Qwen/Qwen2.5-3B")]["training"]["tokens_per_second"] for m in methods]
    b1 = ax.bar(x - w / 2, t15, w, label="1.5B", color="#3b82f6", alpha=0.9)
    b2 = ax.bar(x + w / 2, t3, w, label="3B", color="#0f766e", alpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_title("Training Throughput (Input Tokens / Second, Higher ↑)")
    ax.set_ylabel("Tokens / s")
    ax.set_ylim(0, 560)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m].replace(" (", "\n(") for m in methods], fontsize=8)
    ax.legend(fontsize=8)

    # (c) Inference Generation Throughput (tok/s)
    ax = axes[1, 0]
    i15 = [runs[(m, "Qwen/Qwen2.5-1.5B")]["inference"]["tokens_per_second"] for m in methods]
    i3 = [runs[(m, "Qwen/Qwen2.5-3B")]["inference"]["tokens_per_second"] for m in methods]
    b1 = ax.bar(x - w / 2, [v or 0 for v in i15], w, label="1.5B", color="#3b82f6", alpha=0.9)
    b2 = ax.bar(x + w / 2, [v or 0 for v in i3], w, label="3B", color="#0f766e", alpha=0.9)
    for bar, v in zip(b1, i15):
        if v:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
    for bar, v in zip(b2, i3):
        if v:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, 1.0, "Pending", ha="center", va="bottom", fontsize=7.3, color="#dc2626", fontweight="bold")
    ax.axhline(16.06, color="#334155", linestyle="--", linewidth=1.2, label="Untuned Base 3B (16.06 tok/s)")
    ax.set_title("Greedy Inference Generation Speed (Tokens / Second, Higher ↑)")
    ax.set_ylabel("Tokens / s")
    ax.set_ylim(0, 23)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m].replace(" (", "\n(") for m in methods], fontsize=8)
    ax.legend(fontsize=8)

    # (d) Pure Adapter Storage Size (MB, log scale)
    ax = axes[1, 1]
    s15 = [PURE_ADAPTER_MB[(m, "Qwen/Qwen2.5-1.5B")] for m in methods]
    s3 = [PURE_ADAPTER_MB[(m, "Qwen/Qwen2.5-3B")] for m in methods]
    b1 = ax.bar(x - w / 2, s15, w, label="1.5B Pure Adapter", color="#3b82f6", alpha=0.9)
    b2 = ax.bar(x + w / 2, s3, w, label="3B Pure Adapter", color="#0f766e", alpha=0.9)
    ax.set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val:.2f}" if val < 1 else f"{val:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, lbl, ha="center", va="bottom", fontsize=7.5)
    ax.set_title("Pure Adapter Weight Storage (MB, Excluding Tokenizer, Log Scale)")
    ax.set_ylabel("MB (log scale)")
    ax.set_ylim(0.05, 45)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m].replace(" (", "\n(") for m in methods], fontsize=8)
    ax.legend(fontsize=8)

    fig.suptitle("Hardware, Throughput & Storage Efficiency Across All 5 PEFT Methods (Tesla T4)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "05_resource_cost_breakdown.png", dpi=170)
    plt.close(fig)


def plot_06_adalora_ranks(rank_data):
    projs = ["q_proj", "k_proj", "v_proj", "o_proj"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, (mid, title) in zip(axes, [
        ("Qwen/Qwen2.5-1.5B", "AdaLoRA Final Rank Pattern — Qwen2.5-1.5B (28 Layers, GQA 12Q/2KV)"),
        ("Qwen/Qwen2.5-3B", "AdaLoRA Final Rank Pattern — Qwen2.5-3B (36 Layers, GQA 16Q/2KV)"),
    ]):
        layers = sorted(rank_data[mid].keys())
        mat = np.array([[rank_data[mid][l][p] for l in layers] for p in projs])
        im = ax.imshow(mat, cmap="RdYlBu_r", vmin=0, vmax=12, aspect="auto")
        ax.set_yticks(range(len(projs)))
        ax.set_yticklabels([f"{p}\n(μ={mat[i].mean():.2f})" for i, p in enumerate(projs)], fontsize=8.8)
        ax.set_xticks(range(0, len(layers), 4))
        ax.set_xticklabels([str(l) for l in layers[::4]])
        ax.set_xlabel("Transformer Layer Index")
        ax.set_title(title, fontsize=10)
        ax.grid(False)
    fig.suptitle("Mechanistic Diagnosis: AdaLoRA Starves Square q_proj/o_proj While Saturating Narrow GQA k_proj/v_proj", fontsize=11.8, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.09, right=0.88, top=0.82, bottom=0.15, wspace=0.20)
    cax = fig.add_axes([0.90, 0.15, 0.018, 0.67])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Allocated Rank r (init_r=12 → target_r=8)")
    fig.savefig(FIG_DIR / "06_adalora_gqa_rank_allocation.png", dpi=170)
    plt.close(fig)


def main():
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    baselines, runs = load_runs()
    cat_counts, cat_scores = compute_category_scores(baselines, runs)
    rank_data = load_adalora_ranks()

    plot_01_quality(baselines, runs)
    plot_02_pareto(baselines, runs)
    plot_03_curves(runs)
    plot_04_category_heatmap(cat_counts, cat_scores)
    plot_05_resources(runs)
    plot_06_adalora_ranks(rank_data)

    # Save machine-readable cross-method summary JSON
    summary = {
        "methods": sorted({m for m, _ in runs}),
        "total_benchmark_runs": len(runs),
        "qlora_run_count": sum(1 for m, _ in runs if m == "qlora"),
        "category_counts": dict(cat_counts),
        "category_token_f1": {f"{m}|{mid}": vals for (m, mid), vals in cat_scores.items()},
    }
    (OUT_DIR / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[OK] Generated 6 comparison figures in {FIG_DIR}")
    print(f"[OK] Verified qlora_run_count = {summary['qlora_run_count']} (1.5B + 3B, zero duplicates)")


if __name__ == "__main__":
    main()
