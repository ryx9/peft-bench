#!/usr/bin/env python3
"""Generate clean, minimal charts matching the TrustLLM visual language
(#0B5394 Royal Blue, #08736A Teal, #915200 Amber, #536576 Slate on pure #FFFFFF)
directly from real benchmark JSON artifacts."""

from pathlib import Path
import json
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "artifacts" / "runs"
COMP_JSON = ROOT / "artifacts" / "reports" / "comparison" / "comparison_summary.json"
OUT_DIR = ROOT / "docs" / "slides" / "academic_figures"

# TrustLLM-inspired crisp palette
BLUE     = "#0B5394"
TEAL     = "#08736A"
AMBER    = "#C97A00"
SLATE    = "#536576"
CHARCOAL = "#1F2A36"
GRID     = "#DCE4EC"
BG       = "#FFFFFF"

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

POINT_STYLE = {
    "lora":          {"color": BLUE,  "alpha": 0.96, "edge": BLUE},
    "qlora":         {"color": "#4E8AC2", "alpha": 0.85, "edge": BLUE},
    "ia3":           {"color": TEAL,  "alpha": 0.96, "edge": TEAL},
    "prompt_tuning": {"color": "#4CA89F", "alpha": 0.78, "edge": TEAL},
    "adalora":       {"color": AMBER, "alpha": 0.90, "edge": "#915200"},
}


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.alpha": 0.75,
        "grid.linestyle": "-",
        "grid.linewidth": 0.65,
        "text.color": CHARCOAL,
        "axes.labelcolor": SLATE,
        "xtick.color": CHARCOAL,
        "ytick.color": SLATE,
        "font.size": 10.2,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 9.2,
        "legend.frameon": False,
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
        raw = subprocess.check_output(
            ["git", "show", f"origin/adalora:artifacts/runs/adalora/{run_name}/checkpoint/adapter_config.json"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        cfg = json.loads(raw)
        by_layer = {}
        for k, mask in cfg["rank_pattern"].items():
            parts = k.split(".")
            layer_idx = int(parts[parts.index("layers") + 1])
            proj = next(p for p in ("q_proj", "k_proj", "v_proj", "o_proj") if p in parts)
            by_layer.setdefault(layer_idx, {})[proj] = sum(mask)
        result[mid] = by_layer
    return result


def save_png(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def fig1_quality(baselines, runs):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.35))
    x = np.arange(len(METHODS))
    w = 0.37

    specs = [
        ("bertscore_f1", "BERTScore F1  (Higher is better)", (0.872, 0.8975), "{:.3f}"),
        ("rougeL",       "ROUGE-L  (Higher is better)",      (0.265, 0.394),  "{:.3f}"),
        ("perplexity",   "Perplexity  (Lower is better)",    (4.85, 6.26),    "{:.2f}"),
    ]

    for ax, (field, title, ylim, fmt) in zip(axes, specs):
        v15, v3 = [], []
        for m in METHODS:
            if m == "base":
                v15.append(baselines["Qwen/Qwen2.5-1.5B"].get(field))
                v3.append(baselines["Qwen/Qwen2.5-3B"].get(field))
            else:
                v15.append(runs[(m, "Qwen/Qwen2.5-1.5B")]["evaluation"].get(field))
                v3.append(runs[(m, "Qwen/Qwen2.5-3B")]["evaluation"].get(field))

        b15 = ax.bar(x - w / 2, [v or 0 for v in v15], w, edgecolor="white", linewidth=0.7)
        b3  = ax.bar(x + w / 2, [v or 0 for v in v3],  w, edgecolor="white", linewidth=0.7)

        for i, bar in enumerate(b15):
            bar.set_facecolor("#C6D1D9" if i == 0 else BLUE)
            bar.set_alpha(0.85 if i == 0 else 0.90)
        for i, bar in enumerate(b3):
            bar.set_facecolor("#8FA1B0" if i == 0 else TEAL)
            bar.set_alpha(0.88 if i == 0 else 0.92)

        if v3[0] is not None:
            ax.axhline(v3[0], color=SLATE, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)

        span = ylim[1] - ylim[0]
        for i, (bar, v) in enumerate(zip(b15, v15)):
            if v is not None:
                rot = 90 if field == "bertscore_f1" else 0
                xn = -0.04 if rot else (-0.14 if (field == "rougeL" and i == 0) else 0.0)
                ax.text(
                    bar.get_x() + bar.get_width() / 2 + xn, v + span * 0.016,
                    fmt.format(v), ha="center", va="bottom",
                    fontsize=7.6 if rot else 7.7, color=CHARCOAL, rotation=rot,
                    fontweight="bold" if i == 1 else "normal",
                )
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, ylim[0] + span * 0.04, "—",
                        ha="center", va="bottom", fontsize=9.0, color=SLATE)

        for i, (bar, v) in enumerate(zip(b3, v3)):
            if v is not None:
                rot = 90 if field == "bertscore_f1" else 0
                xn = 0.04 if rot else (0.14 if (field == "rougeL" and i == 0) else 0.0)
                ax.text(
                    bar.get_x() + bar.get_width() / 2 + xn, v + span * 0.016,
                    fmt.format(v), ha="center", va="bottom",
                    fontsize=7.6 if rot else 7.7, color=CHARCOAL, rotation=rot,
                    fontweight="bold" if i == 1 else "normal",
                )

        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in METHODS], fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=10, loc="left", color=CHARCOAL)
        ax.grid(axis="x", visible=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, alpha=0.90, label="PEFT — Qwen2.5-1.5B"),
        plt.Rectangle((0, 0), 1, 1, facecolor=TEAL, alpha=0.92, label="PEFT — Qwen2.5-3B"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#C6D1D9", label="Untuned Base (1.5B)"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#8FA1B0", label="Untuned Base (3B)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=2.0)
    save_png(fig, "ac_fig1_quality")


def fig2_efficiency(baselines, runs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 3.25))

    panels = [
        (ax1, "Adapter Size (MB, log scale — smaller is better)", True,
         lambda m, mid, r: PURE_MB[(m, mid)], "Quality vs. Storage Size"),
        (ax2, "Response Latency (seconds — faster is better)", False,
         lambda m, mid, r: r["inference"]["latency_ms"] / 1000.0, "Quality vs. Serving Speed"),
    ]

    offsets_mb = {
        ("lora", "3B"): (-54, 4),
        ("qlora", "3B"): (9, -4),
        ("ia3", "3B"): (-38, 7),
        ("prompt_tuning", "3B"): (9, -4),
        ("adalora", "3B"): (-16, -15),
        ("lora", "1.5B"): (-54, 4),
        ("qlora", "1.5B"): (-58, -13),
        ("ia3", "1.5B"): (9, -4),
        ("prompt_tuning", "1.5B"): (9, -8),
        ("adalora", "1.5B"): (-58, -13),
    }
    offsets_lat = {
        ("lora", "3B"): (9, 3),
        ("qlora", "3B"): (-64, 6),
        ("ia3", "3B"): (9, 4),
        ("prompt_tuning", "3B"): (8, -13),
        ("adalora", "3B"): (-64, -14),
        ("lora", "1.5B"): (-58, 5),
        ("qlora", "1.5B"): (9, -4),
        ("ia3", "1.5B"): (-42, 7),
        ("prompt_tuning", "1.5B"): (9, -5),
        ("adalora", "1.5B"): (-62, -14),
    }

    for ax, xlabel, logx, xfn, title in panels:
        pts_3 = []
        off = offsets_mb if logx else offsets_lat
        for m in PEFT_ONLY:
            st = POINT_STYLE[m]
            for mid, marker, tag in [("Qwen/Qwen2.5-1.5B", "o", "1.5B"), ("Qwen/Qwen2.5-3B", "D", "3B")]:
                r = runs[(m, mid)]
                y = r["evaluation"].get("bertscore_f1")
                xv = xfn(m, mid, r)
                if tag == "3B":
                    pts_3.append((xv, y))
                ax.scatter(
                    xv, y,
                    color=st["color"], alpha=st["alpha"], marker=marker,
                    s=92 if tag == "3B" else 74,
                    edgecolors=CHARCOAL if tag == "3B" else st["edge"],
                    linewidths=1.1 if tag == "3B" else 0.8,
                    zorder=5,
                )
                dx, dy = off[(m, tag)]
                ax.annotate(
                    f"{SHORT[m]} {tag}", (xv, y),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.0,
                    fontweight="bold" if (tag == "3B" and m in ("lora", "ia3", "prompt_tuning")) else "normal",
                    color=CHARCOAL,
                )

        pts_3.sort(key=lambda t: t[0])
        front, best_y = [], -1
        for px, py in pts_3:
            if py > best_y:
                front.append((px, py))
                best_y = py
        ax.plot([p[0] for p in front], [p[1] for p in front], color=BLUE, linestyle="-.", linewidth=1.4, alpha=0.8, zorder=3)
        ax.axhline(baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"], color=SLATE, linestyle="--", linewidth=0.95, alpha=0.75)

        if logx:
            ax.set_xscale("log")
            ax.set_xlim(0.075, 48)
            ax.text(44, baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"] + 0.00045, "Base 3B", ha="right", va="bottom", fontsize=7.8, color=SLATE)
            ax.text(0.09, 0.8942, "↖ Better & Smaller", ha="left", va="top", fontsize=8.3, fontweight="bold", color=TEAL)
        else:
            ax.set_xlim(2.55, 6.75)
            ax.text(6.65, baselines["Qwen/Qwen2.5-3B"]["bertscore_f1"] + 0.00045, "Base 3B", ha="right", va="bottom", fontsize=7.8, color=SLATE)
            ax.text(2.62, 0.8942, "↖ Better & Faster", ha="left", va="top", fontsize=8.3, fontweight="bold", color=TEAL)

        ax.set_ylim(0.8748, 0.8952)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("BERTScore F1")
        ax.set_title(title, pad=10, loc="left", color=CHARCOAL)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, markersize=6.8, label="1.5B Model"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=SLATE, markeredgecolor=CHARCOAL, markersize=6.8, label="3B Model"),
        plt.Line2D([0], [0], color=BLUE, linestyle="-.", linewidth=1.4, label="3B Best Trade-Off Line"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=BLUE, markersize=7.2, label="LoRA / QLoRA"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=TEAL, markersize=7.2, label="IA³ / Prompt Tuning"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=AMBER, markersize=7.2, label="AdaLoRA"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=6, frameon=False, fontsize=8.6)
    fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=2.2)
    save_png(fig, "ac_fig2_efficiency")


def fig3_categories():
    comp = json.loads(COMP_JSON.read_text())
    cat_f1 = comp["category_token_f1"]
    counts = comp["category_counts"]

    cats = [
        "classification",
        "information_extraction",
        "closed_qa",
        "summarization",
        "brainstorming",
        "open_qa",
        "general_qa",
        "creative_writing",
    ]
    pretty = {
        "classification": f"Classification ({counts['classification']})",
        "information_extraction": f"Info Extraction ({counts['information_extraction']})",
        "closed_qa": f"Closed QA ({counts['closed_qa']})",
        "summarization": f"Summarization ({counts['summarization']})",
        "brainstorming": f"Brainstorming ({counts['brainstorming']})",
        "open_qa": f"Open QA ({counts['open_qa']})",
        "general_qa": f"General QA ({counts['general_qa']})",
        "creative_writing": f"Creative Writing ({counts['creative_writing']})",
    }

    cats_rev = list(reversed(cats))
    y = np.arange(len(cats_rev))
    h = 0.25

    base_v = [cat_f1["base|Qwen/Qwen2.5-1.5B"][c] for c in cats_rev]
    lora_v = [cat_f1["lora|Qwen/Qwen2.5-1.5B"][c] for c in cats_rev]
    ia3_v  = [cat_f1["ia3|Qwen/Qwen2.5-1.5B"][c] for c in cats_rev]

    fig, ax = plt.subplots(figsize=(6.0, 3.65))
    ax.barh(y + h, lora_v, h, label="LoRA (FP16)", color=BLUE, alpha=0.92, edgecolor="white", linewidth=0.5)
    ax.barh(y,     ia3_v,  h, label=r"IA$^3$ (4-bit)", color=TEAL, alpha=0.92, edgecolor="white", linewidth=0.5)
    ax.barh(y - h, base_v, h, label="Untuned Base", color="#B8C5D0", edgecolor="white", linewidth=0.5)

    for i, c in enumerate(cats_rev):
        delta = lora_v[i] - base_v[i]
        if delta > 0.04:
            ax.text(lora_v[i] + 0.012, y[i] + h, f"+{delta:.2f}", va="center", ha="left", fontsize=8.4, fontweight="bold", color=BLUE)

    ax.set_yticks(y)
    ax.set_yticklabels([pretty[c] for c in cats_rev], fontsize=8.8)
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("Token-F1 Score (Qwen2.5-1.5B)")
    ax.set_title("Gains by Dolly-15k Task Type", pad=24, loc="left", color=CHARCOAL)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=8.6)

    fig.tight_layout()
    save_png(fig, "ac_fig3_categories")


def fig5_adalora_ranks(rank_data):
    projs = ["q_proj", "o_proj", "k_proj", "v_proj"]
    m15, s15, m3, s3 = [], [], [], []
    for p in projs:
        vals15 = [rank_data["Qwen/Qwen2.5-1.5B"][l][p] for l in sorted(rank_data["Qwen/Qwen2.5-1.5B"])]
        vals3  = [rank_data["Qwen/Qwen2.5-3B"][l][p] for l in sorted(rank_data["Qwen/Qwen2.5-3B"])]
        m15.append(np.mean(vals15)); s15.append(np.std(vals15))
        m3.append(np.mean(vals3));   s3.append(np.std(vals3))

    fig, ax = plt.subplots(figsize=(6.0, 3.65))
    x = np.arange(len(projs))
    w = 0.34
    b1 = ax.bar(x - w / 2, m15, w, yerr=s15, capsize=3.5, error_kw={"elinewidth": 1.0, "ecolor": CHARCOAL}, label="1.5B", color=BLUE, alpha=0.92)
    b2 = ax.bar(x + w / 2, m3,  w, yerr=s3,  capsize=3.5, error_kw={"elinewidth": 1.0, "ecolor": CHARCOAL}, label="3B",   color=TEAL, alpha=0.92)

    ax.axhline(8.0,  color=CHARCOAL, linestyle="--", linewidth=1.2, label="Target Avg (r = 8)")
    ax.axhline(12.0, color=AMBER,    linestyle=":",  linewidth=1.3, label="Start (r = 12)")

    for bar, v, sd in zip(b1, m15, s15):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=BLUE)
    for bar, v, sd in zip(b2, m3, s3):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(projs, fontsize=9.6, fontweight="bold")
    ax.set_ylabel("Final Allocated Rank (Mean ± SD)")
    ax.set_ylim(0, 14.5)
    ax.set_title("AdaLoRA Final Rank Allocation", pad=24, loc="left", color=CHARCOAL)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=4, frameon=False, fontsize=8.0, columnspacing=0.9, handlelength=1.4)

    fig.tight_layout()
    save_png(fig, "ac_fig5_adalora_ranks")


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baselines, runs = load_data()
    rank_data = load_adalora_ranks()
    fig1_quality(baselines, runs)
    fig2_efficiency(baselines, runs)
    fig3_categories()
    fig5_adalora_ranks(rank_data)
    print(f"[OK] Generated 4 TrustLLM-styled charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
