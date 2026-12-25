#!/usr/bin/env python3
"""Generate publication-grade benchmark report figures (PDF + 300 DPI PNG) into docs/report/figures/."""

from pathlib import Path
import json
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "artifacts" / "runs"
OUT_DIR = ROOT / "docs" / "report" / "figures"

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
COLORS = {
    "lora": "#1d4ed8",
    "qlora": "#0f766e",
    "ia3": "#15803d",
    "prompt_tuning": "#b45309",
    "adalora": "#6d28d9",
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


def setup_report_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#cbd5e1",
        "grid.alpha": 0.55,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.edgecolor": "#cbd5e1",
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


def load_adalora_ranks():
    result = {}
    for mid, run_name in [
        ("Qwen/Qwen2.5-1.5B", "qwen25-15b-adalora-seed-1"),
        ("Qwen/Qwen2.5-3B", "qwen25-3b-adalora-seed-1"),
    ]:
        try:
            raw = subprocess.check_output(
                ["git", "show", f"origin/adalora:artifacts/runs/adalora/{run_name}/checkpoint/adapter_config.json"],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            cfg = json.loads(raw)
            rp = cfg["rank_pattern"]
            by_layer = {}
            for k, mask in rp.items():
                parts = k.split(".")
                layer_idx = int(parts[parts.index("layers") + 1])
                proj = next(p for p in ("q_proj", "k_proj", "v_proj", "o_proj") if p in parts)
                by_layer.setdefault(layer_idx, {})[proj] = sum(mask)
            result[mid] = by_layer
        except Exception:
            result[mid] = {}
    return result


def save_both(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_quality_scaling(baselines, runs):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.25))
    x = np.arange(len(METHODS))
    w = 0.37

    specs = [
        ("bertscore_f1", "(a) BERTScore F1 (Higher Better)", (0.871, 0.8965), "{:.4f}", True),
        ("rougeL", "(b) ROUGE-L (Higher Better)", (0.265, 0.390), "{:.3f}", True),
        ("perplexity", "(c) Response Perplexity (Lower Better)", (4.85, 6.22), "{:.2f}", False),
    ]

    for ax, (field, title, ylim, fmt, higher_better) in zip(axes, specs):
        v15, v3 = [], []
        for m in METHODS:
            if m == "base":
                v15.append(baselines["Qwen/Qwen2.5-1.5B"].get(field))
                v3.append(baselines["Qwen/Qwen2.5-3B"].get(field))
            else:
                v15.append(runs[(m, "Qwen/Qwen2.5-1.5B")]["evaluation"].get(field))
                v3.append(runs[(m, "Qwen/Qwen2.5-3B")]["evaluation"].get(field))

        b15 = ax.bar(x - w / 2, [v or 0 for v in v15], w, label="Qwen2.5-1.5B", color="#2563eb", alpha=0.88, edgecolor="white", linewidth=0.5)
        b3 = ax.bar(x + w / 2, [v or 0 for v in v3], w, label="Qwen2.5-3B", color="#0f766e", alpha=0.90, edgecolor="white", linewidth=0.5)

        span = ylim[1] - ylim[0]
        for bar, v in zip(b15, v15):
            if v is not None:
                ax.text(bar.get_x() + bar.get_width() / 2 - 0.05, v + span * 0.014, fmt.format(v), ha="center", va="bottom", fontsize=6.0, color="#1e293b", rotation=90 if field == "bertscore_f1" else 0)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, ylim[0] + span * 0.03, "—", ha="center", va="bottom", fontsize=7.5, color="#94a3b8")
        for bar, v in zip(b3, v3):
            if v is not None:
                ax.text(bar.get_x() + bar.get_width() / 2 + 0.05, v + span * 0.014, fmt.format(v), ha="center", va="bottom", fontsize=6.0, color="#0f172a", rotation=90 if field == "bertscore_f1" else 0)

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=7.5)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)

    axes[0].legend(loc="upper right", fontsize=7.6)
    fig.tight_layout(w_pad=1.6)
    save_both(fig, "fig1_quality_scaling")


def fig2_pareto_frontiers(baselines, runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85))

    panels = [
        (ax1, "Pure Adapter Weights (MB, log scale)", True, lambda m, mid, r: PURE_MB[(m, mid)], "(a) Quality vs. Adapter Storage Footprint"),
        (ax2, "Mean Greedy Generation Latency (s, lower is better)", False, lambda m, mid, r: r["inference"]["latency_ms"] / 1000.0, "(b) Quality vs. Generation Latency"),
    ]

    for ax, xlabel, logx, xfn, title in panels:
        pts_15, pts_3 = [], []
        for m in PEFT_ONLY:
            for mid, marker, tag in [("Qwen/Qwen2.5-1.5B", "o", "1.5B"), ("Qwen/Qwen2.5-3B", "D", "3B")]:
                r = runs[(m, mid)]
                y = r["evaluation"].get("bertscore_f1")
                xv = xfn(m, mid, r)
                if y is None or xv is None:
                    continue
                (pts_15 if tag == "1.5B" else pts_3).append((xv, y))
                ax.scatter(
                    xv, y,
                    color=COLORS[m],
                    marker=marker,
                    s=70 if tag == "3B" else 64,
                    edgecolors="#0f172a" if tag == "3B" else "white",
                    linewidths=0.95,
                    zorder=5,
                )
                dx, dy = 6, 3
                if logx:
                    if m == "qlora" and tag == "1.5B":
                        dx, dy = -48, -12
                    elif m == "lora" and tag == "1.5B":
                        dx, dy = -44, 5
                    elif m == "qlora" and tag == "3B":
                        dx, dy = -48, -11
                    elif m == "lora" and tag == "3B":
                        dx, dy = -44, 4
                    elif m == "ia3" and tag == "3B":
                        dx, dy = -34, 7
                    elif m == "ia3" and tag == "1.5B":
                        dx, dy = 7, -4
                    elif m == "prompt_tuning" and tag == "3B":
                        dx, dy = 7, -11
                    elif m == "prompt_tuning" and tag == "1.5B":
                        dx, dy = 7, -10
                    elif m == "adalora" and tag == "1.5B":
                        dx, dy = -12, -13
                    elif m == "adalora" and tag == "3B":
                        dx, dy = 6, -11
                else:
                    if m == "lora" and tag == "3B":
                        dx, dy = 7, 3
                    elif m == "qlora" and tag == "3B":
                        dx, dy = -44, 5
                    elif m == "ia3" and tag == "3B":
                        dx, dy = 7, 4
                    elif m == "prompt_tuning" and tag == "3B":
                        dx, dy = 8, -4
                    elif m == "lora" and tag == "1.5B":
                        dx, dy = -44, 5
                    elif m == "qlora" and tag == "1.5B":
                        dx, dy = 7, -4
                    elif m == "ia3" and tag == "1.5B":
                        dx, dy = -36, -11
                    elif m == "prompt_tuning" and tag == "1.5B":
                        dx, dy = 7, -10
                    elif m == "adalora" and tag == "1.5B":
                        dx, dy = -44, -12
                    elif m == "adalora" and tag == "3B":
                        dx, dy = -44, -12
                ax.annotate(f"{SHORT[m]} {tag}", (xv, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.1, color="#1e293b")

        # Draw Pareto frontier for 3B (minimize x, maximize y)
        pts_3.sort(key=lambda t: t[0])
        front = []
        best_y = -1
        for px, py in pts_3:
            if py > best_y:
                front.append((px, py))
                best_y = py
        if len(front) >= 2:
            ax.plot([p[0] for p in front], [p[1] for p in front], color="#0f172a", linestyle="-.", linewidth=1.0, alpha=0.55, zorder=3)

        ax.axhline(baselines["Qwen/Qwen2.5-1.5B"]["bertscore_f1"], color="#64748b", linestyle=":", linewidth=1.0)
        ax.axhline(baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"], color="#334155", linestyle="--", linewidth=1.0)

        if logx:
            ax.set_xscale("log")
            ax.set_xlim(0.08, 32)
        else:
            ax.set_xlim(2.5, 6.85)
        ax.set_ylim(0.8745, 0.8942)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Held-Out BERTScore F1")
        ax.set_title(title)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markersize=6.5, label="Qwen2.5-1.5B"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#475569", markeredgecolor="#0f172a", markersize=6.5, label="Qwen2.5-3B"),
        plt.Line2D([0], [0], color="#0f172a", linestyle="-.", linewidth=1.0, alpha=0.65, label="3B Pareto Frontier"),
        plt.Line2D([0], [0], color="#334155", linestyle="--", linewidth=1.0, label="Untuned Base (1.5B / 3B)"),
    ] + [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=COLORS[m], markersize=7, label=SHORT[m])
        for m in PEFT_ONLY
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.6, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.08, 1, 1], w_pad=2.0)
    save_both(fig, "fig2_pareto_frontiers")


def fig3_training_and_time(runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.35))

    # (a) Smoothed training loss on Qwen2.5-3B (deduplicated by step)
    for m in PEFT_ONLY:
        pts = runs[(m, "Qwen/Qwen2.5-3B")]["training"]["train_loss"]
        dedup = {}
        for p in pts:
            dedup[p["step"]] = p["loss"]
        steps = np.array(sorted(dedup.keys()))
        losses = np.array([dedup[s] for s in steps])
        win = 11
        kernel = np.ones(win) / win
        smooth = np.convolve(losses, kernel, mode="valid")
        s_steps = steps[win // 2: len(steps) - win // 2]
        ax1.plot(s_steps, smooth, label=SHORT[m], color=COLORS[m], linewidth=1.55, alpha=0.92)

    for ep_step, lbl in [(751, "Ep 1"), (1502, "Ep 2")]:
        ax1.axvline(ep_step, color="#94a3b8", linestyle=":", linewidth=0.9)
        ax1.text(ep_step + 22, 1.532, lbl, fontsize=7.2, color="#64748b")

    ax1.set_xlabel("Optimizer Step (Effective Batch Size = 16)")
    ax1.set_ylabel("Smoothed Training Loss")
    ax1.set_title("(a) Training Loss Convergence (Qwen2.5-3B)")
    ax1.set_xlim(0, 2260)
    ax1.set_ylim(1.52, 1.88)
    ax1.legend(loc="upper right", ncol=2, fontsize=7.5)

    # (b) 3-epoch training wall-clock time
    x = np.arange(len(PEFT_ONLY))
    w = 0.36
    t15 = [runs[(m, "Qwen/Qwen2.5-1.5B")]["training"]["training_time_seconds"] / 3600 for m in PEFT_ONLY]
    t3 = [runs[(m, "Qwen/Qwen2.5-3B")]["training"]["training_time_seconds"] / 3600 for m in PEFT_ONLY]
    b1 = ax2.bar(x - w / 2, t15, w, label="Qwen2.5-1.5B", color="#2563eb", alpha=0.88, edgecolor="white", linewidth=0.5)
    b2 = ax2.bar(x + w / 2, t3, w, label="Qwen2.5-3B", color="#0f766e", alpha=0.90, edgecolor="white", linewidth=0.5)
    for bars in (b1, b2):
        for bar in bars:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.16, f"{bar.get_height():.2f}h", ha="center", va="bottom", fontsize=6.9, color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([LABELS[m] for m in PEFT_ONLY], fontsize=7.8)
    ax2.set_ylabel("Wall-Clock Time (Hours, Tesla T4)")
    ax2.set_ylim(0, 10.6)
    ax2.set_title("(b) 3-Epoch Training Time Across Methods")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig3_training_and_time")


def fig4_adalora_gqa(rank_data):
    projs = ["q_proj", "o_proj", "k_proj", "v_proj"]
    labels = ["q_proj", "o_proj", "k_proj", "v_proj"]

    m15, s15, m3, s3 = [], [], [], []
    for p in projs:
        vals15 = [rank_data["Qwen/Qwen2.5-1.5B"][l][p] for l in sorted(rank_data["Qwen/Qwen2.5-1.5B"])]
        vals3 = [rank_data["Qwen/Qwen2.5-3B"][l][p] for l in sorted(rank_data["Qwen/Qwen2.5-3B"])]
        m15.append(np.mean(vals15))
        s15.append(np.std(vals15))
        m3.append(np.mean(vals3))
        s3.append(np.std(vals3))

    fig, ax = plt.subplots(figsize=(5.3, 3.05))
    x = np.arange(len(projs))
    w = 0.34
    b1 = ax.bar(x - w / 2, m15, w, yerr=s15, capsize=3, error_kw={"elinewidth": 0.9, "ecolor": "#334155"}, label="Qwen2.5-1.5B", color="#2563eb", alpha=0.88)
    b2 = ax.bar(x + w / 2, m3, w, yerr=s3, capsize=3, error_kw={"elinewidth": 0.9, "ecolor": "#334155"}, label="Qwen2.5-3B", color="#0f766e", alpha=0.90)

    ax.axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.1, label=r"Target Avg Rank ($\bar{r}=8$)")
    ax.axhline(12.0, color="#64748b", linestyle=":", linewidth=1.0, label=r"Initial Rank ($r_{\mathrm{init}}=12$)")

    for bar, v, sd in zip(b1, m15, s15):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.32, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1e293b")
    for bar, v, sd in zip(b2, m3, s3):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.32, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#0f172a")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Final Allocated SVD Rank (r)")
    ax.set_ylim(0, 14.0)
    ax.set_title("AdaLoRA Final Rank Allocation by Projection", pad=30)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.1, ncol=2)
    fig.tight_layout()
    save_both(fig, "fig4_adalora_ranks")


def main():
    setup_report_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baselines, runs = load_data()
    rank_data = load_adalora_ranks()
    fig1_quality_scaling(baselines, runs)
    fig2_pareto_frontiers(baselines, runs)
    fig3_training_and_time(runs)
    fig4_adalora_gqa(rank_data)
    print(f"[OK] Generated 4 benchmark report figures (PDF + PNG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
