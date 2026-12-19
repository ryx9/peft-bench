#!/usr/bin/env python3
"""Generate clean 4-color presentation figures directly from artifacts/runs/ into docs/slides/figures/."""

from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "artifacts" / "runs"
OUT_DIR = ROOT / "docs" / "slides" / "figures"

# Strict 4-color palette (+ pure white background)
NAVY = "#0F172A"
COBALT = "#2563EB"
TEAL = "#0D9488"
SLATE = "#64748B"

METHODS = ["base", "lora", "qlora", "ia3", "prompt_tuning", "adalora"]
PEFT_ONLY = ["lora", "qlora", "ia3", "prompt_tuning", "adalora"]

LABELS = {
    "base": "Base",
    "lora": "LoRA",
    "qlora": "QLoRA",
    "ia3": r"IA$^3$",
    "prompt_tuning": "Prompt\nTuning",
    "adalora": "AdaLoRA",
}
SHORT = {
    "base": "Base",
    "lora": "LoRA",
    "qlora": "QLoRA",
    "ia3": r"IA$^3$",
    "prompt_tuning": "Prompt Tuning",
    "adalora": "AdaLoRA",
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

# Family-based 4-color encoding for scatter points
METHOD_STYLE = {
    "lora":          {"color": COBALT, "alpha": 1.00, "edge": NAVY},
    "qlora":         {"color": COBALT, "alpha": 0.48, "edge": COBALT},
    "ia3":           {"color": TEAL,   "alpha": 1.00, "edge": NAVY},
    "prompt_tuning": {"color": TEAL,   "alpha": 0.48, "edge": TEAL},
    "adalora":       {"color": SLATE,  "alpha": 0.90, "edge": NAVY},
}


def setup_slide_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Noto Sans"],
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": SLATE,
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": SLATE,
        "grid.alpha": 0.18,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "font.size": 10.2,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.2,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": SLATE,
        "legend.framealpha": 0.92,
        "pdf.fonttype": 42,
    })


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


def save_fig(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_slide5_adapter_scale(runs):
    """Horizontal log-scale chart of pure adapter storage footprint (MB) for Slide 5."""
    order = ["prompt_tuning", "ia3", "adalora", "qlora", "lora"]
    y = np.arange(len(order))
    h = 0.34

    mb15 = [PURE_MB[(m, "Qwen/Qwen2.5-1.5B")] for m in order]
    mb3 = [PURE_MB[(m, "Qwen/Qwen2.5-3B")] for m in order]

    fig, ax = plt.subplots(figsize=(5.8, 4.15))
    b15 = ax.barh(y - h / 2, mb15, h, label="Qwen2.5-1.5B", color=COBALT, alpha=0.92, edgecolor="white", linewidth=0.6)
    b3 = ax.barh(y + h / 2, mb3, h, label="Qwen2.5-3B", color=TEAL, alpha=0.92, edgecolor="white", linewidth=0.6)

    for bar, v in zip(b15, mb15):
        lbl = f"{v:.2f} MB" if v >= 1 else f"{v:.3f} MB"
        ax.text(v * 1.14, bar.get_y() + bar.get_height() / 2, lbl, va="center", ha="left", fontsize=8.6, color=NAVY)
    for bar, v in zip(b3, mb3):
        lbl = f"{v:.2f} MB" if v >= 1 else f"{v:.3f} MB"
        ax.text(v * 1.14, bar.get_y() + bar.get_height() / 2, lbl, va="center", ha="left", fontsize=8.6, color=NAVY, fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlim(0.08, 72)
    ax.set_ylim(-0.62, 4.55)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[m] for m in order], fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Pure Adapter Weight Size (MB, log scale)", labelpad=6)
    ax.set_title("Adapter Storage Footprint (90× Spread)", pad=26, loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=9.2)

    # Clean 90x span callout in wide-open lower-right whitespace
    ax.annotate(
        "90× smaller\nthan LoRA 3B",
        xy=(0.68, 0.17),
        xytext=(2.6, 0.17),
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.35),
    )

    fig.tight_layout()
    save_fig(fig, "slide5_adapter_scale")


def make_slide6_accuracy(baselines, runs):
    """Clean 3-panel accuracy comparison (BERTScore F1, ROUGE-L, Perplexity) for Slide 6."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.65))
    x = np.arange(len(METHODS))
    w = 0.37

    specs = [
        ("bertscore_f1", "BERTScore F1  (↑ Higher Better)", (0.872, 0.8970), "{:.4f}", True),
        ("rougeL",       "ROUGE-L  (↑ Higher Better)",      (0.265, 0.394),  "{:.3f}", True),
        ("perplexity",   "Response Perplexity  (↓ Lower Better)", (4.85, 6.24), "{:.2f}", False),
    ]

    for idx, (ax, (field, title, ylim, fmt, _)) in enumerate(zip(axes, specs)):
        v15, v3 = [], []
        for m in METHODS:
            if m == "base":
                v15.append(baselines["Qwen/Qwen2.5-1.5B"].get(field))
                v3.append(baselines["Qwen/Qwen2.5-3B"].get(field))
            else:
                v15.append(runs[(m, "Qwen/Qwen2.5-1.5B")]["evaluation"].get(field))
                v3.append(runs[(m, "Qwen/Qwen2.5-3B")]["evaluation"].get(field))

        c15 = [SLATE if m == "base" else COBALT for m in METHODS]
        c3 = [NAVY if m == "base" else TEAL for m in METHODS]
        a15 = [0.55 if m == "base" else 0.92 for m in METHODS]
        a3 = [0.75 if m == "base" else 0.94 for m in METHODS]

        b15 = ax.bar(x - w / 2, [v or 0 for v in v15], w, edgecolor="white", linewidth=0.6)
        b3 = ax.bar(x + w / 2, [v or 0 for v in v3], w, edgecolor="white", linewidth=0.6)

        for bar, col, alp in zip(b15, c15, a15):
            bar.set_facecolor(col)
            bar.set_alpha(alp)
        for bar, col, alp in zip(b3, c3, a3):
            bar.set_facecolor(col)
            bar.set_alpha(alp)

        if v3[0] is not None:
            ax.axhline(v3[0], color=SLATE, linestyle=":", linewidth=1.1, alpha=0.85, zorder=1)

        span = ylim[1] - ylim[0]
        for i, (bar, v) in enumerate(zip(b15, v15)):
            if v is not None:
                rot = 90 if field == "bertscore_f1" else 0
                offset = span * 0.015
                xnudge = -0.05 if rot else (-0.09 if (field == "rougeL" and i == 0) else 0.0)
                ax.text(
                    bar.get_x() + bar.get_width() / 2 + xnudge,
                    v + offset,
                    fmt.format(v),
                    ha="center",
                    va="bottom",
                    fontsize=7.4 if rot else 7.6,
                    color=NAVY,
                    rotation=rot,
                    fontweight="bold" if i == 1 else "normal",
                )
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, ylim[0] + span * 0.04, "—", ha="center", va="bottom", fontsize=9.0, color=SLATE)

        for i, (bar, v) in enumerate(zip(b3, v3)):
            if v is not None:
                rot = 90 if field == "bertscore_f1" else 0
                offset = span * 0.015
                xnudge = 0.05 if rot else (0.09 if (field == "rougeL" and i == 0) else 0.0)
                ax.text(
                    bar.get_x() + bar.get_width() / 2 + xnudge,
                    v + offset,
                    fmt.format(v),
                    ha="center",
                    va="bottom",
                    fontsize=7.4 if rot else 7.6,
                    color=NAVY,
                    rotation=rot,
                    fontweight="bold" if i == 1 else "normal",
                )

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=8.6)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=10, loc="left")
        ax.grid(axis="x", visible=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=COBALT, alpha=0.92, label="PEFT — Qwen2.5-1.5B"),
        plt.Rectangle((0, 0), 1, 1, facecolor=TEAL, alpha=0.94, label="PEFT — Qwen2.5-3B"),
        plt.Rectangle((0, 0), 1, 1, facecolor=SLATE, alpha=0.55, label="Untuned Base (1.5B)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=NAVY, alpha=0.75, label="Untuned Base (3B)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=9.4)
    fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=1.8)
    save_fig(fig, "slide6_accuracy")


def make_slide7_efficiency(baselines, runs):
    """Clean 2-panel efficiency figure (Quality vs Latency Pareto + 3-Epoch Train Time) for Slide 7."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Quality vs Latency Pareto ---
    pts_3 = []
    offsets = {
        ("lora", "3B"): (9, 3),
        ("qlora", "3B"): (-68, 6),
        ("ia3", "3B"): (9, 4),
        ("prompt_tuning", "3B"): (8, -14),
        ("adalora", "3B"): (-64, -14),
        ("lora", "1.5B"): (-62, 5),
        ("qlora", "1.5B"): (9, -4),
        ("ia3", "1.5B"): (-48, -14),
        ("prompt_tuning", "1.5B"): (9, -4),
        ("adalora", "1.5B"): (-64, -14),
    }

    for m in PEFT_ONLY:
        st = METHOD_STYLE[m]
        for mid, marker, tag in [("Qwen/Qwen2.5-1.5B", "o", "1.5B"), ("Qwen/Qwen2.5-3B", "D", "3B")]:
            r = runs[(m, mid)]
            y = r["evaluation"].get("bertscore_f1")
            xv = r["inference"]["latency_ms"] / 1000.0
            if tag == "3B":
                pts_3.append((xv, y))
            ax1.scatter(
                xv, y,
                color=st["color"],
                alpha=st["alpha"],
                marker=marker,
                s=95 if tag == "3B" else 82,
                edgecolors=NAVY if tag == "3B" else st["edge"],
                linewidths=1.25 if tag == "3B" else 0.9,
                zorder=5,
            )
            dx, dy = offsets[(m, tag)]
            ax1.annotate(
                f"{SHORT[m]} {tag}",
                (xv, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.2,
                fontweight="bold" if (tag == "3B" and m in ("lora", "ia3", "prompt_tuning")) else "normal",
                color=NAVY,
            )

    # 3B Pareto frontier (minimize latency, maximize BERTScore F1)
    pts_3.sort(key=lambda t: t[0])
    front = []
    best_y = -1
    for px, py in pts_3:
        if py > best_y:
            front.append((px, py))
            best_y = py
    ax1.plot([p[0] for p in front], [p[1] for p in front], color=NAVY, linestyle="-.", linewidth=1.4, alpha=0.75, zorder=3)

    ax1.axhline(baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"], color=SLATE, linestyle="--", linewidth=1.0, alpha=0.8)
    ax1.text(6.62, baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"] + 0.00045, "Base 3B", ha="right", va="bottom", fontsize=8.0, color=SLATE)
    ax1.text(2.65, 0.8929, "↖ Ideal (Higher Quality, Faster)", ha="left", va="top", fontsize=8.2, fontweight="bold", color=TEAL)

    ax1.set_xlim(2.55, 6.72)
    ax1.set_ylim(0.8748, 0.8942)
    ax1.set_xlabel("Mean Greedy Latency per Example (s, ↓ Faster)")
    ax1.set_ylabel("Held-Out BERTScore F1 (↑)")
    ax1.set_title("(a) Quality vs. Inference Latency Pareto", pad=10, loc="left")

    # Compact legend for Panel (a)
    h1 = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, markersize=7, label="1.5B"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=SLATE, markeredgecolor=NAVY, markersize=7, label="3B"),
        plt.Line2D([0], [0], color=NAVY, linestyle="-.", linewidth=1.4, label="3B Pareto Frontier"),
    ]
    ax1.legend(handles=h1, loc="lower left", fontsize=8.4, frameon=True)

    # --- Panel (b): 3-Epoch Wall-Clock Training Time ---
    x = np.arange(len(PEFT_ONLY))
    w = 0.36
    t15 = [runs[(m, "Qwen/Qwen2.5-1.5B")]["training"]["training_time_seconds"] / 3600 for m in PEFT_ONLY]
    t3 = [runs[(m, "Qwen/Qwen2.5-3B")]["training"]["training_time_seconds"] / 3600 for m in PEFT_ONLY]

    b1 = ax2.bar(x - w / 2, t15, w, label="Qwen2.5-1.5B", color=COBALT, alpha=0.92, edgecolor="white", linewidth=0.6)
    b2 = ax2.bar(x + w / 2, t3, w, label="Qwen2.5-3B", color=TEAL, alpha=0.94, edgecolor="white", linewidth=0.6)

    for bars in (b1, b2):
        for i, bar in enumerate(bars):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.18,
                f"{bar.get_height():.2f}h",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if i in (0, 3) else "normal",
                color=NAVY,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[m] for m in PEFT_ONLY], fontsize=9.0, fontweight="medium")
    ax2.set_ylabel("3-Epoch Wall-Clock Time (Hours, Tesla T4)")
    ax2.set_ylim(0, 10.6)
    ax2.set_title("(b) Training Time on Single Tesla T4 (↓ Faster)", pad=10, loc="left")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "slide7_efficiency")


def main():
    setup_slide_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baselines, runs = load_data()
    make_slide5_adapter_scale(runs)
    make_slide6_accuracy(baselines, runs)
    make_slide7_efficiency(baselines, runs)
    print(f"[OK] Generated 3 slide figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
