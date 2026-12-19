#!/usr/bin/env python3
"""Generate clean, simplified benchmark figures for the executive PEFT PDF report."""

from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "artifacts" / "runs"
OUT_DIR = ROOT / "artifacts" / "reports" / "comparison" / "figures_simple"

METHODS = ["base", "lora", "qlora", "ia3", "prompt_tuning", "adalora"]
PEFT_ONLY = ["lora", "qlora", "ia3", "prompt_tuning", "adalora"]
LABELS = {
    "base": "Base\n(Untuned)",
    "lora": "LoRA",
    "qlora": "QLoRA",
    "ia3": "IA³",
    "prompt_tuning": "Prompt\nTuning",
    "adalora": "AdaLoRA",
}
SHORT = {
    "base": "Base",
    "lora": "LoRA",
    "qlora": "QLoRA",
    "ia3": "IA³",
    "prompt_tuning": "Prompt Tuning",
    "adalora": "AdaLoRA",
}
COLORS = {
    "lora": "#2563eb",
    "qlora": "#0891b2",
    "ia3": "#059669",
    "prompt_tuning": "#d97706",
    "adalora": "#7c3aed",
}
PURE_MB = {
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


def load_data():
    baselines = {}
    for p in sorted((RUNS_DIR / "base").glob("base-*/eval_metrics.json")):
        d = json.loads(p.read_text())
        mid = d.get("model_id") or ("Qwen/Qwen2.5-1.5B" if "15b" in p.parent.name else "Qwen/Qwen2.5-3B")
        baselines[mid] = d

    runs = {}
    for p in sorted(RUNS_DIR.rglob("metrics.json")):
        if "checkpoint" in p.parts or "trainer" in p.parts:
            continue
        m = json.loads(p.read_text())
        phase = m.get("phase", "pilot" if m["run_id"].startswith("pilot-") else "benchmark")
        if phase != "benchmark":
            continue
        method = str(m.get("method") or p.parent.parent.name).lower()
        runs[(method, m["model"]["id"])] = m
    return baselines, runs


def style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.4,
        "grid.linestyle": "--",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
    })


def fig1_quality(baselines, runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(len(METHODS))
    w = 0.36

    for ax, field, title, ylim, fmt in [
        (ax1, "bertscore_f1", "Semantic Quality — BERTScore F1 (Higher ↑)", (0.870, 0.8945), "{:.4f}"),
        (ax2, "rougeL", "Lexical Overlap — ROUGE-L (Higher ↑)", (0.26, 0.382), "{:.3f}"),
    ]:
        v15, v3 = [], []
        for m in METHODS:
            if m == "base":
                v15.append(baselines["Qwen/Qwen2.5-1.5B"].get(field))
                v3.append(baselines["Qwen/Qwen2.5-3B"].get(field))
            else:
                v15.append(runs[(m, "Qwen/Qwen2.5-1.5B")]["evaluation"].get(field))
                v3.append(runs[(m, "Qwen/Qwen2.5-3B")]["evaluation"].get(field))

        b15 = ax.bar(x - w / 2, [v or 0 for v in v15], w, label="Qwen2.5-1.5B", color="#2563eb", alpha=0.90, edgecolor="white")
        b3 = ax.bar(x + w / 2, [v or 0 for v in v3], w, label="Qwen2.5-3B", color="#0d9488", alpha=0.90, edgecolor="white")

        for bar, v in zip(b15, v15):
            if v is not None:
                ax.text(bar.get_x() + bar.get_width() / 2 - 0.02, v + (ylim[1] - ylim[0]) * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=6.9, color="#1e293b")
        for bar, v in zip(b3, v3):
            if v is not None:
                ax.text(bar.get_x() + bar.get_width() / 2 + 0.02, v + (ylim[1] - ylim[0]) * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=6.9, color="#1e293b")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, ylim[0] + (ylim[1] - ylim[0]) * 0.03, "—", ha="center", va="bottom", fontsize=9, color="#94a3b8")

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)

    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "simple_01_quality_bars.png", dpi=180)
    plt.close(fig)


def fig2_tradeoffs(baselines, runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

    for ax, xlabel, logx, xfn, title in [
        (ax1, "Pure Adapter Size (MB, Log Scale)", True, lambda m, mid, r: PURE_MB[(m, mid)], "Quality vs Adapter Footprint"),
        (ax2, "Inference Generation Speed (Tokens / Second)", False, lambda m, mid, r: r["inference"]["tokens_per_second"], "Quality vs Inference Speed"),
    ]:
        for m in PEFT_ONLY:
            for mid, marker, tag in [("Qwen/Qwen2.5-1.5B", "o", "1.5B"), ("Qwen/Qwen2.5-3B", "D", "3B")]:
                r = runs[(m, mid)]
                y = r["evaluation"].get("bertscore_f1")
                xv = xfn(m, mid, r)
                if y is None or xv is None:
                    continue
                ax.scatter(
                    xv, y,
                    color=COLORS[m],
                    marker=marker,
                    s=95 if tag == "3B" else 88,
                    edgecolors="#0f172a" if tag == "3B" else "white",
                    linewidths=1.1,
                    zorder=4,
                )
                dx, dy = 7, 4
                if m == "adalora" and tag == "1.5B":
                    dy = -13
                if m == "qlora" and tag == "1.5B" and logx:
                    dx, dy = -48, -14
                if m == "qlora" and tag == "3B" and logx:
                    dx, dy = -52, 4
                if m == "prompt_tuning" and tag == "1.5B" and not logx:
                    dx, dy = -68, 6
                if m == "ia3" and tag == "1.5B" and not logx:
                    dx, dy = 6, -12
                ax.annotate(f"{SHORT[m]} {tag}", (xv, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color="#1e293b")

        ax.axhline(baselines["Qwen/Qwen2.5-1.5B"]["bertscore_f1"], color="#64748b", linestyle=":", linewidth=1.2)
        ax.axhline(baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"], color="#334155", linestyle="--", linewidth=1.2)
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(0.08, 28)
        else:
            ax.set_xlim(8, 22)
        ax.set_ylim(0.8745, 0.8925)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Held-Out BERTScore F1")
        ax.set_title(title)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markersize=8, label="1.5B (Circle)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#475569", markeredgecolor="#0f172a", markersize=8, label="3B (Diamond)"),
    ] + [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=COLORS[m], markersize=9, label=SHORT[m])
        for m in PEFT_ONLY
    ] + [
        plt.Line2D([0], [0], color="#475569", linestyle="--", linewidth=1.2, label="Untuned Base (1.5B / 3B)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    fig.savefig(OUT_DIR / "simple_02_efficiency_tradeoff.png", dpi=180)
    plt.close(fig)


def fig3_footprint(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(PEFT_ONLY))
    w = 0.36

    # Training hours
    t15 = [runs[(m, "Qwen/Qwen2.5-1.5B")]["training"]["training_time_seconds"] / 3600 for m in PEFT_ONLY]
    t3 = [runs[(m, "Qwen/Qwen2.5-3B")]["training"]["training_time_seconds"] / 3600 for m in PEFT_ONLY]
    b1 = ax1.bar(x - w / 2, t15, w, label="Qwen2.5-1.5B", color="#2563eb", alpha=0.90, edgecolor="white")
    b2 = ax1.bar(x + w / 2, t3, w, label="Qwen2.5-3B", color="#0d9488", alpha=0.90, edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"{bar.get_height():.2f}h", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[m] for m in PEFT_ONLY], fontsize=8.8)
    ax1.set_ylabel("Hours (3 Epochs on Tesla T4)")
    ax1.set_ylim(0, 10.6)
    ax1.set_title("Training Wall-Clock Time (Lower ↓)")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Pure adapter storage (log scale)
    s15 = [PURE_MB[(m, "Qwen/Qwen2.5-1.5B")] for m in PEFT_ONLY]
    s3 = [PURE_MB[(m, "Qwen/Qwen2.5-3B")] for m in PEFT_ONLY]
    b1 = ax2.bar(x - w / 2, s15, w, label="Qwen2.5-1.5B", color="#2563eb", alpha=0.90, edgecolor="white")
    b2 = ax2.bar(x + w / 2, s3, w, label="Qwen2.5-3B", color="#0d9488", alpha=0.90, edgecolor="white")
    ax2.set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            lbl = f"{val:.2f}" if val < 1 else f"{val:.1f}"
            ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{lbl} MB", ha="center", va="bottom", fontsize=7.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[m] for m in PEFT_ONLY], fontsize=8.8)
    ax2.set_ylabel("Pure Adapter Weights (MB, Log Scale)")
    ax2.set_ylim(0.05, 42)
    ax2.set_title("Adapter Storage Footprint (Lower ↓)")
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "simple_03_compute_footprint.png", dpi=180)
    plt.close(fig)


def main():
    style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baselines, runs = load_data()
    fig1_quality(baselines, runs)
    fig2_tradeoffs(baselines, runs)
    fig3_footprint(runs)
    print(f"[OK] Generated 3 clean benchmark figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
