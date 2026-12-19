// Executive & Graphical PEFT Benchmark Report
// Structure: (a) Problem Introduction, (b) Achievables Summary,
//            (c) Simple Benchmark Metrics, (d) Visual Overview & Repo Link
// Compile: typst compile --root . docs/SUMMARY_REPORT.typ docs/PEFT_Benchmark_Summary_Report.pdf

#let navy = rgb("#0f2942")
#let slate = rgb("#334155")
#let muted = rgb("#64748b")
#let blue = rgb("#2563eb")
#let teal = rgb("#0d9488")
#let green = rgb("#059669")
#let amber = rgb("#d97706")
#let purple = rgb("#7c3aed")
#let bg-light = rgb("#f8fafc")
#let border-col = rgb("#cbd5e1")
#let repo-url = "https://github.com/ryx9/peft-bench/"

#set document(
  title: "PEFT Benchmark Summary Report — Qwen2.5 on Dolly-15k",
  author: "ryx9/peft-bench",
)

#set page(
  paper: "a4",
  margin: (top: 17mm, bottom: 16mm, left: 15mm, right: 15mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(font: "Noto Sans", size: 7.8pt, fill: muted)
      #grid(
        columns: (1fr, auto),
        align: (left, right),
        [PEFT Benchmark Report — Qwen2.5-1.5B & Qwen2.5-3B on Dolly-15k],
        link(repo-url)[#text(fill: blue)[github.com/ryx9/peft-bench]],
      )
      #v(-4pt)
      #line(length: 100%, stroke: 0.5pt + border-col)
    ]
  },
  footer: context {
    set text(font: "Noto Sans", size: 7.8pt, fill: muted)
    line(length: 100%, stroke: 0.5pt + border-col)
    v(-5pt)
    grid(
      columns: (1fr, auto),
      align: (left, right),
      [Source & Benchmarks: #link(repo-url)[#text(fill: slate)[https://github.com/ryx9/peft-bench/]]],
      [Page #counter(page).display("1 of 1", both: true)],
    )
  },
)

#set text(font: "Noto Sans", size: 9.2pt, fill: rgb("#0f172a"), lang: "en")
#set par(justify: false, leading: 0.62em, spacing: 0.68em)

#show heading.where(level: 1): it => {
  v(9pt, weak: true)
  block(breakable: false)[
    #set text(font: "Noto Sans", size: 12.2pt, weight: "bold", fill: navy)
    #it
    #v(-4pt)
    #line(length: 100%, stroke: 1.2pt + blue.lighten(45%))
  ]
  v(4pt)
}

#show heading.where(level: 2): it => {
  v(6pt, weak: true)
  block(breakable: false)[
    #set text(font: "Noto Sans", size: 9.8pt, weight: "bold", fill: slate)
    #it
  ]
  v(2pt)
}

#let bench-table(columns: auto, align: left, header-cells, ..rows) = {
  set text(font: "Noto Sans", size: 8pt)
  set par(justify: false, leading: 0.45em)
  table(
    columns: columns,
    align: align,
    inset: (x: 5pt, y: 4.5pt),
    stroke: (x, y) => (
      top: if y == 0 { 1.2pt + navy } else if y == 1 { 0.8pt + navy } else { 0.4pt + border-col },
      bottom: 0.4pt + border-col,
    ),
    fill: (x, y) => if y == 0 { navy } else if calc.odd(y) { white } else { bg-light },
    table.header(..header-cells.map(c => text(fill: white, weight: "bold", c))),
    ..rows,
  )
}

#let fig-card(path, title, caption) = block(
  width: 100%,
  breakable: false,
  fill: white,
  stroke: 0.6pt + border-col,
  radius: 5pt,
  inset: (x: 8pt, y: 8pt),
)[
  #text(size: 8.6pt, weight: "bold", fill: navy)[#title]
  #v(4pt)
  #align(center)[#image(path, width: 100%)]
  #v(3pt)
  #text(size: 7.7pt, fill: muted)[#caption]
]

// =========================================================================
// HEADER BANNER
// =========================================================================
#block(
  width: 100%,
  fill: navy,
  radius: 7pt,
  inset: (x: 16pt, y: 14pt),
)[
  #grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    [
      #text(size: 7.8pt, weight: "bold", fill: rgb("#7dd3fc"), tracking: 0.9pt)[
        PARAMETER-EFFICIENT FINE-TUNING BENCHMARK
      ]
      #v(3pt)
      #text(size: 17pt, weight: "bold", fill: white)[
        PEFT Methods Evaluation Report
      ]
      #v(2pt)
      #text(size: 9.4pt, fill: rgb("#cbd5e1"))[
        LoRA · QLoRA · IA#super[3] · Prompt Tuning · AdaLoRA on Qwen2.5-1.5B & Qwen2.5-3B
      ]
    ],
    box(
      fill: rgb("#1e3a5f"),
      stroke: 0.6pt + rgb("#38bdf8"),
      radius: 4pt,
      inset: (x: 9pt, y: 6pt),
    )[
      #text(size: 7.2pt, fill: rgb("#7dd3fc"), weight: "bold")[GITHUB REPOSITORY] \
      #link(repo-url)[#text(size: 8pt, fill: white, weight: "bold")[github.com/ryx9/peft-bench]]
    ]
  )
  #v(8pt)
  #line(length: 100%, stroke: 0.5pt + rgb("#334155"))
  #v(5pt)
  #set text(size: 7.8pt, fill: rgb("#cbd5e1"))
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 8pt,
    [#text(fill: white, weight: "bold")[Dataset:] Databricks Dolly-15k (15,011 examples)],
    [#text(fill: white, weight: "bold")[Evaluation:] Held-Out Test Set (n = 1,501)],
    [#text(fill: white, weight: "bold")[GPU Target:] NVIDIA Tesla T4 (15 GB VRAM)],
  )
]

#v(6pt)

// =========================================================================
// (a) INTRODUCTION TO THE PROBLEM
// =========================================================================
= 1. Introduction to the Problem

Adapting pretrained Large Language Models (LLMs) to follow open-domain user instructions through full-parameter fine-tuning is computationally expensive: updating every weight requires storing full-precision parameters, gradients, and optimizer states across billions of weights, quickly exceeding the 15 GB memory ceiling of accessible GPUs such as the NVIDIA Tesla T4.

*Parameter-Efficient Fine-Tuning (PEFT)* overcomes this barrier by freezing the pretrained backbone and training only a tiny set of task-specific parameters—typically *0.001% to 0.21%* of model weights—optionally paired with 4-bit NormalFloat (NF4) base quantization. However, PEFT techniques differ substantially in *how* they adapt a model and how they trade off generation quality, adapter storage, training speed, and inference latency.

This project benchmarks *five distinct PEFT families* under a unified protocol on untuned *Qwen2.5-1.5B* and *Qwen2.5-3B* base models using the *Databricks Dolly-15k* instruction dataset (`12,009` train / `1,501` validation / `1,501` test, 3 epochs, greedy decoding):

#v(2pt)
#grid(
  columns: (1fr, 1fr, 1fr, 1fr, 1fr),
  gutter: 5pt,
  ..((
    ("LoRA", "Low-rank FP16 updates (r=8) on attention", blue),
    ("QLoRA", "Low-rank updates (r=8) on 4-bit NF4 base", teal),
    ("IA³", "Learned elementwise activation rescaling", green),
    ("Prompt Tuning", "20 trainable soft virtual input tokens", amber),
    ("AdaLoRA", "Dynamic SVD rank allocation (r=12 → 8)", purple),
  ).map(((name, desc, col)) => block(
    width: 100%,
    fill: bg-light,
    stroke: (top: 2pt + col, left: 0.4pt + border-col, right: 0.4pt + border-col, bottom: 0.4pt + border-col),
    radius: 4pt,
    inset: (x: 6pt, y: 6pt),
  )[
    #text(size: 8.3pt, weight: "bold", fill: col)[#name]
    #v(2pt)
    #text(size: 7.2pt, fill: slate)[#desc]
  ]))
)

// =========================================================================
// (b) SUMMARY OF ACHIEVABLES
// =========================================================================
= 2. Summary of Results & Achievables

Every PEFT method successfully adapts untuned base Qwen2.5 models into concise, instruction-following assistants on a single 15 GB Tesla T4 GPU—delivering consistent gains in both semantic quality (*BERTScore F1*) and lexical alignment (*ROUGE-L*), while shrinking trainable weights by *500× to 75,000×* compared to full fine-tuning.

#v(2pt)
#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  gutter: 7pt,
  ..((
    ("Peak 3B Quality", "0.8906", "QLoRA BERTScore F1\n(+0.0794 ROUGE-L)", teal),
    ("Peak 1.5B Quality", "0.8882", "LoRA BERTScore F1\n(1.7229 Test Loss)", blue),
    ("Ultra-Compact", "0.12 MB", "Prompt Tuning Weights\n(0.002% Trainable)", amber),
    ("Fastest Decoding", "19.8 tok/s", "Prompt Tuning (1.5B)\n15.5 tok/s on 3B", green),
  ).map(((lbl, val, sub, col)) => block(
    width: 100%,
    fill: white,
    stroke: (left: 3pt + col, top: 0.5pt + border-col, right: 0.5pt + border-col, bottom: 0.5pt + border-col),
    radius: 4pt,
    inset: (x: 8pt, y: 7pt),
  )[
    #text(size: 7.3pt, fill: muted, weight: "bold")[#lbl]
    #v(2pt)
    #text(size: 13.5pt, weight: "bold", fill: col)[#val]
    #v(2pt)
    #text(size: 7.2pt, fill: slate)[#sub]
  ]))
)

#v(4pt)

*Key Achievables by Method:*
- *LoRA (Top 1.5B Quality & Fast Training):* Achieves the highest 1.5B semantic and lexical scores (`0.8882` BERTScore F1, `0.3553` ROUGE-L, `5.60` perplexity) in just `3.62` training hours at `17.58 tok/s` inference.
- *QLoRA (Top 3B Quality Under 15 GB VRAM):* Achieves the highest overall quality across the entire benchmark on 3B (`0.8906` BERTScore F1, `0.3628` ROUGE-L, `5.24` perplexity, `-0.68` PPL reduction vs untuned base) using only `8.38 GiB` peak allocated VRAM.
- *IA#super[3] (Best Quality-to-Size Balance):* Reaches `0.8887` BERTScore F1 on 3B (`0.3511` ROUGE-L) using just *1.02–1.59 MB* of adapter weights (`8.9×` smaller than LoRA/QLoRA) and delivers strong speed in both training (`3.92–5.75 h`) and inference (`12.17–15.77 tok/s`).
- *Prompt Tuning (Extreme Compression & Highest Throughput):* Trains only *30.7K–41.0K* parameters (*0.12–0.16 MB* — up to *90× smaller* than LoRA), trains 3B in `5.17 h`, and achieves the fastest inference of any adapted model (`19.75 tok/s` on 1.5B; `15.47 tok/s` on 3B).
- *AdaLoRA (Adaptive Rank Budget):* Dynamically allocates singular-value ranks across attention layers to match an average rank of `r = 8`, achieving `+0.0091` BERTScore F1 and `+0.0498` ROUGE-L gains on 3B with `7.31–12.19 MB` final adapter storage.

#pagebreak()

// =========================================================================
// (c) BENCHMARK METRICS
// =========================================================================
= 3. Benchmark Metrics

All models are evaluated on the identical held-out Dolly-15k test set ($n = 1,501$, greedy decoding, `max_new_tokens = 128`) on single NVIDIA Tesla T4 GPUs. Adapter storage reflects pure adapter weight files (`safetensors` + config), and trainable percentages are expressed relative to the full dense backbone (`1.54B` / `3.09B`).

== 3.1 Generation Quality & Language Modeling Performance

#bench-table(
  columns: (0.65fr, 1.35fr, 0.85fr, 0.8fr, 0.85fr, 0.8fr, 0.85fr, 0.85fr),
  align: (center, left, right, right, right, right, right, right),
  ([Model], [Method], [BERTScore F1], [$Delta$ BERT], [ROUGE-L], [$Delta$ ROUGE-L], [Test Loss], [Perplexity]),
  [1.5B], [Untuned Base], [0.8782], [—], [0.2840], [—], [—], [—],
  [1.5B], [*LoRA*], [*0.8882*], [*+0.0100*], [*0.3553*], [*+0.0713*], [*1.7229*], [*5.6007*],
  [1.5B], [QLoRA], [0.8874], [+0.0092], [0.3503], [+0.0664], [1.7563], [5.7912],
  [1.5B], [IA#super[3]], [0.8846], [+0.0064], [0.3419], [+0.0580], [1.7675], [5.8563],
  [1.5B], [Prompt Tuning], [0.8829], [+0.0047], [0.3273], [+0.0433], [1.7759], [5.9055],
  [1.5B], [AdaLoRA], [0.8824], [+0.0042], [0.3199], [+0.0359], [1.7877], [5.9757],
  [3B], [Untuned Base], [0.8760], [—], [0.2834], [—], [1.7792], [5.9249],
  [3B], [*QLoRA*], [*0.8906*], [*+0.0146*], [*0.3628*], [*+0.0794*], [*1.6571*], [*5.2440*],
  [3B], [IA#super[3]], [0.8887], [+0.0127], [0.3511], [+0.0677], [1.6637], [5.2789],
  [3B], [Prompt Tuning], [0.8856], [+0.0096], [0.3401], [+0.0567], [1.6706], [5.3152],
  [3B], [AdaLoRA], [0.8851], [+0.0091], [0.3332], [+0.0498], [1.6817], [5.3749],
  [3B], [LoRA], [—], [—], [—], [—], [—], [—],
)

#v(6pt)

== 3.2 Efficiency, Footprint & Runtime Performance

#bench-table(
  columns: (0.55fr, 1.2fr, 0.95fr, 0.85fr, 0.8fr, 0.8fr, 0.8fr, 0.85fr, 0.85fr),
  align: (center, left, right, right, right, right, right, right, right),
  ([Model], [Method], [Trainable Params], [% Dense Base], [Adapter Size], [Peak VRAM], [Train Time], [Train Speed], [Infer Speed]),
  [1.5B], [LoRA], [2,179,072], [0.141%], [8.34 MB], [9.15 GiB], [*3.62 h*], [*491.7 tok/s*], [17.58 tok/s],
  [1.5B], [QLoRA], [2,179,072], [0.141%], [8.34 MB], [7.36 GiB], [5.40 h], [329.6 tok/s], [12.04 tok/s],
  [1.5B], [IA#super[3]], [265,216], [0.017%], [1.02 MB], [*7.35 GiB*], [3.92 h], [454.3 tok/s], [15.77 tok/s],
  [1.5B], [Prompt Tuning], [*30,720*], [*0.0020%*], [*0.12 MB*], [7.60 GiB], [3.67 h], [485.6 tok/s], [*19.75 tok/s*],
  [1.5B], [AdaLoRA], [3,269,952], [0.212%], [7.31 MB], [7.36 GiB], [7.05 h], [252.5 tok/s], [11.55 tok/s],
  [3B], [LoRA], [3,686,400], [0.119%], [14.10 MB], [*7.25 GiB*], [5.22 h], [341.3 tok/s], [—],
  [3B], [QLoRA], [3,686,400], [0.119%], [14.10 MB], [8.38 GiB], [6.83 h], [260.6 tok/s], [9.74 tok/s],
  [3B], [IA#super[3]], [414,720], [0.013%], [1.59 MB], [8.35 GiB], [5.75 h], [309.8 tok/s], [12.17 tok/s],
  [3B], [Prompt Tuning], [*40,960*], [*0.0013%*], [*0.16 MB*], [8.61 GiB], [*5.17 h*], [*344.7 tok/s*], [*15.47 tok/s*],
  [3B], [AdaLoRA], [5,531,328], [0.179%], [12.19 MB], [8.38 GiB], [9.26 h], [192.3 tok/s], [9.08 tok/s],
)

#v(8pt)

#fig-card(
  "../artifacts/reports/comparison/figures_simple/simple_01_quality_bars.png",
  "Figure 1 — Generation Quality Across All Methods (1.5B vs 3B)",
  [Comparison of held-out BERTScore F1 (left) and ROUGE-L (right) against untuned base checkpoints. Scaling from 1.5B to 3B consistently lifts every PEFT method across both semantic and lexical metrics.],
)

#pagebreak()

// =========================================================================
// (d) GRAPHICAL OVERVIEW & REPOSITORY
// =========================================================================
= 4. Graphical Comparison & Practical Selection

#fig-card(
  "../artifacts/reports/comparison/figures_simple/simple_02_efficiency_tradeoff.png",
  "Figure 2 — Quality vs Efficiency Trade-Offs (Storage & Decoding Speed)",
  [Left: Held-out BERTScore F1 against pure adapter size (log MB). Right: BERTScore F1 against greedy generation throughput (tokens/s). Upper-left (left panel) and upper-right (right panel) represent the optimal Pareto regions.],
)

#v(8pt)

#fig-card(
  "../artifacts/reports/comparison/figures_simple/simple_03_compute_footprint.png",
  "Figure 3 — Training Wall-Clock Time & Pure Adapter Storage Footprint",
  [Left: 3-epoch training duration on a single NVIDIA Tesla T4 GPU. Right: Pure adapter weight storage (log scale), highlighting the 71×–90× compression advantage of Prompt Tuning and 8.9× savings of IA³.],
)

#v(8pt)

== Practical Method Selection Guide

#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  gutter: 6pt,
  ..((
    ("Highest Quality\n(1.5B / FP16)", "LoRA", "0.8882 F1 · 3.62 h train\n17.6 tok/s · Mergeable", blue),
    ("Highest Quality\n(3B / 15 GB GPU)", "QLoRA", "0.8906 F1 · 0.3628 RL\n5.24 PPL · 8.38 GiB VRAM", teal),
    ("Best Quality /\nSize Balance", "IA³", "0.8887 F1 (3B) · 1.59 MB\n8.9× fewer params", green),
    ("Smallest & Fastest\nMulti-Tenant", "Prompt Tuning", "0.12–0.16 MB weights\n19.8 / 15.5 tok/s", amber),
  ).map(((goal, pick, stat, col)) => block(
    width: 100%,
    fill: bg-light,
    stroke: (top: 2.2pt + col, left: 0.4pt + border-col, right: 0.4pt + border-col, bottom: 0.4pt + border-col),
    radius: 4pt,
    inset: (x: 7pt, y: 7pt),
  )[
    #text(size: 7.2pt, fill: muted)[#goal]
    #v(2pt)
    #text(size: 10pt, weight: "bold", fill: col)[#pick]
    #v(2pt)
    #text(size: 7.2pt, fill: slate)[#stat]
  ]))
)

#v(10pt)

#block(
  width: 100%,
  fill: navy,
  radius: 6pt,
  inset: (x: 14pt, y: 11pt),
)[
  #grid(
    columns: (1fr, auto),
    align: (left + horizon, right + horizon),
    [
      #text(size: 8pt, weight: "bold", fill: rgb("#7dd3fc"), tracking: 0.6pt)[OPEN-SOURCE BENCHMARK REPOSITORY]
      #v(2pt)
      #text(size: 9.5pt, fill: white, weight: "bold")[
        Full code, configurations, evaluation scripts, and artifacts are available on GitHub:
      ]
      #v(2pt)
      #link(repo-url)[#text(size: 9.2pt, fill: rgb("#7dd3fc"), weight: "bold")[https://github.com/ryx9/peft-bench/]]
    ],
    box(
      fill: rgb("#1e3a5f"),
      stroke: 0.6pt + rgb("#38bdf8"),
      radius: 4pt,
      inset: (x: 10pt, y: 6pt),
    )[
      #text(size: 7.6pt, fill: white, weight: "bold")[5 PEFT Methods] \
      #text(size: 7.3pt, fill: rgb("#cbd5e1"))[Qwen2.5-1.5B & 3B]
    ]
  )
]
