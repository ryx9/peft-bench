#set document(
  title: "Benchmarking Different PEFT Models",
  author: "Rizwan Abdullah, Aurangzeb Imran Ayubi, Emmanuel Ilyas, Umer Siddiqui, Syed Agha Ali Shah Kirmani",
)

// Widescreen 16:9 presentation canvas
#set page(
  width: 297mm,
  height: 167mm,
  margin: 0mm,
  fill: white,
)

#set text(
  font: ("Adwaita Sans", "Noto Sans", "DejaVu Sans"),
  size: 10.5pt,
  fill: rgb("#0F172A"),
  lang: "en",
)

// Tight vertical rhythm so slides never collide with the footer
#set par(leading: 0.55em, spacing: 0.45em)

// Strict 4-color palette (+ pure white canvas)
#let navy   = rgb("#0F172A")
#let cobalt = rgb("#2563EB")
#let teal   = rgb("#0D9488")
#let slate  = rgb("#64748B")

// Soft tints strictly derived from the 4 colors
#let bg-subtle = rgb("#F8FAFC")
#let bg-cobalt = rgb("#EFF6FF")
#let bg-teal   = rgb("#F0FDFA")
#let bd-light  = rgb("#E2E8F0")

#let mono(body, size: 9pt, color: slate) = text(
  font: ("JetBrainsMono NF", "DejaVu Sans Mono"),
  size: size,
  fill: color,
  body,
)

#let pill(label, fg: cobalt, bg: bg-cobalt, size: 8pt) = box(
  fill: bg,
  inset: (x: 6.5pt, y: 2.5pt),
  radius: 3pt,
  text(size: size, weight: "bold", fill: fg, label),
)

// Reusable chrome for content slides (Slides 2–8)
#let content-slide(num, section, headline, subtitle: none, headline-size: 19.5pt, body) = {
  block(width: 100%, height: 100%, inset: (x: 15mm, top: 9.5mm, bottom: 7.5mm))[
    // Top eyebrow + subtle progress bar
    #grid(
      columns: (1fr, auto),
      align: (left + horizon, right + horizon),
      text(size: 8.2pt, weight: "bold", tracking: 0.12em, fill: cobalt)[#upper(num + "  ·  " + section)],
      box(width: 26mm, height: 2.2pt, fill: bd-light, radius: 1.5pt, align(left)[
        #box(width: (int(num) / 9) * 26mm, height: 2.2pt, fill: cobalt, radius: 1.5pt)
      ]),
    )
    #v(1.6mm)
    #text(size: headline-size, weight: "bold", fill: navy, tracking: -0.015em)[#headline]
    #if subtitle != none {
      v(1.0mm)
      text(size: 9.6pt, fill: slate)[#subtitle]
    }
    #v(2.0mm)
    #line(length: 100%, stroke: 0.7pt + bd-light)
    #v(3.5mm)

    // Main content region (guaranteed clearance above footer)
    #body

    // Pinned clean footer
    #place(bottom + left)[
      #box(width: 100%)[
        #line(length: 100%, stroke: 0.5pt + bd-light)
        #v(1.8mm)
        #grid(
          columns: (1fr, auto),
          align: (left + horizon, right + horizon),
          [
            #text(size: 8pt, fill: slate)[Benchmarking Different PEFT Models  ·  ]
            #mono("github.com/ryx9/peft-bench", size: 8pt, color: cobalt)
          ],
          mono(num + " / 09", size: 8.2pt, color: slate),
        )
      ]
    ]
  ]
}

// =============================================================================
// SLIDE 1 — TITLE SLIDE
// =============================================================================
#block(width: 100%, height: 100%, fill: navy, inset: (x: 17mm, top: 13mm, bottom: 10mm))[
  #grid(
    columns: (38mm, 18mm, 1fr),
    column-gutter: 2.5mm,
    box(width: 100%, height: 3pt, fill: cobalt, radius: 1.5pt),
    box(width: 100%, height: 3pt, fill: teal, radius: 1.5pt),
    [],
  )

  #v(8mm)
  #text(size: 9.2pt, weight: "bold", tracking: 0.16em, fill: teal)[CONTROLLED MULTI-SCALE EMPIRICAL BENCHMARK]
  #v(2.5mm)
  #text(size: 34pt, weight: "bold", fill: white, tracking: -0.02em)[Benchmarking Different PEFT Models]
  #v(3mm)
  #text(size: 13pt, fill: rgb("#CBD5E1"))[
    LoRA, QLoRA, IA#super[3], Prompt Tuning & AdaLoRA on Untuned Qwen2.5-1.5B and Qwen2.5-3B
  ]

  #v(6mm)
  #stack(
    dir: ltr,
    spacing: 3mm,
    box(fill: rgb("#1E293B"), stroke: 0.6pt + slate, inset: (x: 9pt, y: 4pt), radius: 4pt, text(size: 8.8pt, fill: white)[5 PEFT Paradigms]),
    box(fill: rgb("#1E293B"), stroke: 0.6pt + slate, inset: (x: 9pt, y: 4pt), radius: 4pt, text(size: 8.8pt, fill: white)[2 Untuned Scales (1.5B · 3B)]),
    box(fill: rgb("#1E293B"), stroke: 0.6pt + slate, inset: (x: 9pt, y: 4pt), radius: 4pt, text(size: 8.8pt, fill: white)[Dolly-15k (1,501 Test)]),
    box(fill: rgb("#1E293B"), stroke: 0.6pt + slate, inset: (x: 9pt, y: 4pt), radius: 4pt, text(size: 8.8pt, fill: white)[Single NVIDIA Tesla T4]),
  )

  #v(9.5mm)
  #text(size: 8.2pt, weight: "bold", tracking: 0.14em, fill: slate)[TEAM MEMBERS]
  #v(2.5mm)

  #let member-chip(name, roll, method, accent) = box(
    width: 100%,
    fill: rgb("#162033"),
    stroke: (left: 2.5pt + accent, rest: 0.5pt + rgb("#334155")),
    inset: (x: 9pt, y: 6.5pt),
    radius: (right: 4pt, left: 1pt),
  )[
    #text(size: 10pt, weight: "bold", fill: white)[#name]
    #v(1.2mm)
    #grid(
      columns: (auto, 1fr),
      column-gutter: 5pt,
      align: horizon,
      mono(roll, size: 8.3pt, color: rgb("#CBD5E1")),
      align(right, text(size: 8.3pt, weight: "semibold", fill: accent)[#method]),
    )
  ]

  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 4.5mm,
    row-gutter: 3.5mm,
    member-chip("Rizwan Abdullah", "BSAI23004", "QLoRA", cobalt),
    member-chip("Aurangzeb Imran Ayubi", "BSAI23021", "LoRA", cobalt),
    member-chip("Emmanuel Ilyas", "BSAI23032", "IA³", teal),
    member-chip("Umer Siddiqui", "BSAI23038", "AdaLoRA", slate),
    member-chip("Syed Agha Ali Shah Kirmani", "BSAI23064", "Prompt Tuning", teal),
    box(
      width: 100%,
      fill: rgb("#162033"),
      stroke: (left: 2.5pt + cobalt, rest: 0.5pt + rgb("#334155")),
      inset: (x: 9pt, y: 6.5pt),
      radius: (right: 4pt, left: 1pt),
    )[
      #text(size: 8.0pt, weight: "bold", tracking: 0.10em, fill: slate)[REPOSITORY]
      #v(1.6mm)
      #link("https://github.com/ryx9/peft-bench/")[#mono("github.com/ryx9/peft-bench", size: 8.7pt, color: rgb("#93C5FD"))]
    ],
  )

  #place(bottom + left)[
    #text(size: 8pt, fill: slate)[Controlled PEFT Evaluation on Untuned Qwen2.5 Models]
  ]
  #place(bottom + right)[
    #mono("01 / 09", size: 8.3pt, color: slate)
  ]
]

#pagebreak()

// =============================================================================
// SLIDE 2 — PROBLEM STATEMENT
// =============================================================================
#content-slide(
  "02",
  "Problem Statement",
  "Why Comparing PEFT Methods Remains Unreliable Today",
  subtitle: "Adapting billion-parameter LLMs on a single 15 GiB GPU requires PEFT—yet existing comparisons lack controlled baselines.",
)[
  #let problem-card(num, title, stat, stat-label, bullets, accent) = box(
    width: 100%,
    height: 82mm,
    fill: bg-subtle,
    stroke: (top: 3pt + accent, rest: 0.7pt + bd-light),
    inset: (x: 11pt, y: 10pt),
    radius: (bottom: 5pt, top: 1pt),
  )[
    #grid(
      columns: (auto, 1fr),
      align: horizon,
      column-gutter: 6pt,
      box(fill: accent, inset: (x: 6pt, y: 2.2pt), radius: 3pt, text(size: 8.2pt, weight: "bold", fill: white)[#num]),
      text(size: 11.8pt, weight: "bold", fill: navy)[#title],
    )
    #v(3.5mm)
    #text(size: 17.5pt, weight: "bold", fill: accent)[#stat]
    #v(0.8mm)
    #text(size: 8.4pt, weight: "semibold", fill: slate)[#stat-label]
    #v(3.5mm)
    #line(length: 100%, stroke: 0.5pt + bd-light)
    #v(3.2mm)
    #for b in bullets [
      #grid(
        columns: (8pt, 1fr),
        text(weight: "bold", fill: accent)[•],
        text(size: 9.4pt, fill: navy)[#b],
      )
      #v(2.4mm)
    ]
  ]

  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 5.5mm,
    problem-card(
      "01",
      "The Single-GPU Wall",
      "14.56 GiB",
      "Usable VRAM on NVIDIA Tesla T4",
      (
        "Full SFT stores FP16 weights, gradients, and Adam moments for every parameter.",
        "Rapidly overflows standard academic and cloud GPUs on 1.5B–3B LLMs.",
        "Forces practitioners to optimize only 0.001%–0.21% of weights via PEFT.",
      ),
      cobalt,
    ),
    problem-card(
      "02",
      "Fragmented Benchmarks",
      "5 Paradigms",
      "Additive · Quantized · SVD · Scaling · Soft Prompt",
      (
        "Prior papers mix different base LLMs, sequence lengths, datasets, and GPUs.",
        "Quality-only tables hide 4-bit dequantization slowdowns & adapter size.",
        "Practitioners cannot see the real accuracy vs. speed vs. MB Pareto curve.",
      ),
      teal,
    ),
    problem-card(
      "03",
      "Pre-Aligned Bias",
      "Untuned Base",
      "Required to isolate true instruction adaptation",
      (
        "Fine-tuning already instruction-tuned models masks adapter contribution.",
        "Pre-existing alignment makes weak and strong PEFT methods look close.",
        "Evaluating untuned base models exposes genuine instruction-following gain.",
      ),
      slate,
    ),
  )

  #v(5mm)
  #box(
    width: 100%,
    fill: bg-cobalt,
    stroke: (left: 3.5pt + cobalt, rest: 0.6pt + rgb("#BFDBFE")),
    inset: (x: 12pt, y: 8.5pt),
    radius: (right: 4pt, left: 1pt),
  )[
    #grid(
      columns: (auto, 1fr),
      column-gutter: 10pt,
      align: horizon,
      pill("CORE QUESTION", fg: white, bg: cobalt),
      text(size: 10.4pt, weight: "semibold", fill: navy)[
        Under one identical single-T4 hardware and data budget, which PEFT paradigm wins on quality, training speed, storage, and serving latency?
      ],
    )
  ]
]

#pagebreak()

// =============================================================================
// SLIDE 3 — OUR INTENTION
// =============================================================================
#content-slide(
  "03",
  "Our Intention",
  "One Controlled Protocol Across 5 Methods & 2 Model Scales",
  subtitle: "Treat Qwen2.5 backbones as frozen black boxes and hold data, optimization, hardware, and decoding strictly fixed.",
)[
  #grid(
    columns: (1.18fr, 0.82fr),
    column-gutter: 7mm,
    // Left Column: Controlled Experimental Constants
    [
      #text(size: 9.8pt, weight: "bold", tracking: 0.05em, fill: cobalt)[CONTROLLED EXPERIMENTAL CONSTANTS]
      #v(2.5mm)
      #let spec-row(label, val) = box(
        width: 100%,
        fill: bg-subtle,
        stroke: 0.6pt + bd-light,
        inset: (x: 9.5pt, y: 6.5pt),
        radius: 4pt,
      )[
        #grid(
          columns: (36mm, 1fr),
          column-gutter: 6pt,
          align: (left + top, left + top),
          text(size: 9.3pt, weight: "bold", fill: navy)[#label],
          text(size: 9.2pt, fill: slate)[#val],
        )
      ]
      #stack(
        dir: ttb,
        spacing: 2.6mm,
        spec-row("Frozen Backbones", [Untuned *Qwen2.5-1.5B* (1.54B) & *Qwen2.5-3B* (3.09B) — treated strictly as black boxes]),
        spec-row("Dataset & Split", [*databricks-dolly-15k* (`seed=2025`): *12,009* train · *1,501* val · *1,501* test (8 categories)]),
        spec-row("Loss Masking", [Fixed instruction–context–response template (max *512* tokens); prompt masked with `-100`]),
        spec-row("Training Budget", [*3 epochs* (`2,253` steps), eff. batch *16* (`1 × 16` grad accum), grad checkpointing, `seed=1`]),
        spec-row("Hardware & Eval", [Single *NVIDIA Tesla T4* (`14.56 GiB`); deterministic greedy decoding (`bs=1`, `128` new tokens)]),
      )
    ],
    // Right Column: End-to-End Scorecard
    [
      #text(size: 9.8pt, weight: "bold", tracking: 0.05em, fill: teal)[END-TO-END EVALUATION SCORECARD]
      #v(2.5mm)
      #box(
        width: 100%,
        fill: bg-cobalt,
        stroke: (left: 3pt + cobalt, rest: 0.6pt + rgb("#BFDBFE")),
        inset: (x: 10pt, y: 8pt),
        radius: (right: 4pt, left: 1pt),
      )[
        #text(size: 10.4pt, weight: "bold", fill: cobalt)[1. Generation & Language-Modeling Quality]
        #v(2.2mm)
        #text(size: 9.2pt, fill: navy)[
          • *BERTScore F1* (`roberta-large`) — semantic fidelity\
          • *ROUGE-1 / 2 / L* — lexical & structural overlap\
          • *Response-Only Loss & Perplexity* — probabilistic fit\
          • *Category Breakdown* — all 8 Dolly task types
        ]
      ]
      #v(3mm)
      #box(
        width: 100%,
        fill: bg-teal,
        stroke: (left: 3pt + teal, rest: 0.6pt + rgb("#99F6E4")),
        inset: (x: 10pt, y: 8pt),
        radius: (right: 4pt, left: 1pt),
      )[
        #text(size: 10.4pt, weight: "bold", fill: teal)[2. Deployment & Compute Efficiency]
        #v(2.2mm)
        #text(size: 9.2pt, fill: navy)[
          • *Pure Adapter Size (MB)* — multi-tenant disk cost\
          • *Peak VRAM (GiB)* — single-GPU memory headroom\
          • *3-Epoch Wall Time (h)* — real T4 training cost\
          • *Latency (ms) & tok/s* — greedy serving speed
        ]
      ]
      #v(3mm)
      #box(
        width: 100%,
        fill: navy,
        inset: (x: 10pt, y: 7pt),
        radius: 4pt,
      )[
        #text(size: 9.1pt, fill: white)[
          *Goal:* Build an apples-to-apples, reproducible Pareto guide for real single-GPU LLM fine-tuning.
        ]
      ]
    ],
  )
]

#pagebreak()

// =============================================================================
// SLIDE 4 — MEMBER CONTRIBUTIONS
// =============================================================================
#content-slide(
  "04",
  "Team Contributions",
  "Independent Ownership Across Methods & Dedicated Git Branches",
  subtitle: "Each contributor independently fine-tuned and evaluated one PEFT method across both untuned Qwen2.5-1.5B and Qwen2.5-3B.",
)[
  #table(
    columns: (1.5fr, 0.72fr, 0.92fr, 1.75fr, 1.05fr),
    inset: (x: 8.5pt, y: 6.8pt),
    align: (left + horizon, center + horizon, left + horizon, left + horizon, center + horizon),
    stroke: (x: none, y: 0.6pt + bd-light),
    fill: (col, row) => if row == 0 { navy } else if calc.odd(row) { white } else { bg-subtle },
    table.header(
      text(size: 8.8pt, weight: "bold", fill: white)[Contributor],
      text(size: 8.8pt, weight: "bold", fill: white)[Roll No.],
      text(size: 8.8pt, weight: "bold", fill: white)[PEFT Method],
      text(size: 8.8pt, weight: "bold", fill: white)[Execution Scope],
      text(size: 8.8pt, weight: "bold", fill: white)[Git Branch],
    ),
    text(size: 9.6pt, weight: "bold", fill: navy)[Rizwan Abdullah],
    mono("BSAI23004", size: 8.8pt, color: navy),
    pill("QLoRA (4-bit)", fg: cobalt, bg: bg-cobalt),
    text(size: 9.1pt, fill: slate)[Fine-tuned & evaluated 1.5B + 3B · NF4 double quant],
    mono("master", size: 8.6pt, color: cobalt),

    text(size: 9.6pt, weight: "bold", fill: navy)[Aurangzeb Imran Ayubi],
    mono("BSAI23021", size: 8.8pt, color: navy),
    pill("LoRA (FP16)", fg: cobalt, bg: bg-cobalt),
    text(size: 9.1pt, fill: slate)[Fine-tuned & evaluated 1.5B + 3B · Dense FP16 baseline],
    mono("lora-feat", size: 8.6pt, color: cobalt),

    text(size: 9.6pt, weight: "bold", fill: navy)[Emmanuel Ilyas],
    mono("BSAI23032", size: 8.8pt, color: navy),
    pill("IA³ (4-bit)", fg: teal, bg: bg-teal),
    text(size: 9.1pt, fill: slate)[Fine-tuned & evaluated 1.5B + 3B · Activation rescaling],
    mono("feat/ia3", size: 8.6pt, color: teal),

    text(size: 9.6pt, weight: "bold", fill: navy)[Umer Siddiqui],
    mono("BSAI23038", size: 8.8pt, color: navy),
    pill("AdaLoRA (4-bit)", fg: slate, bg: rgb("#F1F5F9")),
    text(size: 9.1pt, fill: slate)[Fine-tuned & evaluated 1.5B + 3B · Dynamic SVD pruning],
    mono("adalora", size: 8.6pt, color: slate),

    text(size: 9.6pt, weight: "bold", fill: navy)[Syed Agha Ali Shah Kirmani],
    mono("BSAI23064", size: 8.8pt, color: navy),
    pill("Prompt Tuning", fg: teal, bg: bg-teal),
    text(size: 9.1pt, fill: slate)[Fine-tuned & evaluated 1.5B + 3B · 20 virtual prefix tokens],
    mono("feat/prompt-tuning", size: 8.4pt, color: teal),
  )

  #v(5mm)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 5.5mm,
    box(
      width: 100%,
      fill: bg-teal,
      stroke: (left: 3pt + teal, rest: 0.6pt + rgb("#99F6E4")),
      inset: (x: 11pt, y: 8.5pt),
      radius: (right: 4pt, left: 1pt),
    )[
      #text(size: 9.8pt, weight: "bold", fill: teal)[Distinct Branch Architecture]
      #v(1.6mm)
      #text(size: 9.2pt, fill: navy)[
        Separate Git branches are maintained for all five methods in #mono("github.com/ryx9/peft-bench", size: 8.8pt, color: cobalt), cleanly isolating training scripts, configs, and evaluation artifacts.
      ]
    ],
    box(
      width: 100%,
      fill: bg-subtle,
      stroke: (left: 3pt + navy, rest: 0.6pt + bd-light),
      inset: (x: 11pt, y: 8.5pt),
      radius: (right: 4pt, left: 1pt),
    )[
      #text(size: 9.8pt, weight: "bold", fill: navy)[Unified Evaluation Contract]
      #v(1.6mm)
      #text(size: 9.2pt, fill: slate)[
        Every branch emits schema-validated `metrics.json` and `eval_metrics.json` on the identical `1,501`-example test split so all benchmark charts are generated programmatically.
      ]
    ],
  )
]

#pagebreak()

// =============================================================================
// SLIDE 5 — THE FIVE METHODS & GROUNDWORK
// =============================================================================
#content-slide(
  "05",
  "Five PEFT Methods",
  "Five Distinct Mechanisms Spanning a 90× Storage Range",
  subtitle: "Before comparing accuracy and speed, notice how differently each method injects trainable capacity into the frozen backbone.",
)[
  #grid(
    columns: (1.16fr, 0.84fr),
    column-gutter: 6mm,
    align: top,
    // Left: 5 concise structured method rows
    [
      #let method-strip(name, tag, desc, stats, accent, tint) = box(
        width: 100%,
        fill: bg-subtle,
        stroke: (left: 3pt + accent, rest: 0.6pt + bd-light),
        inset: (x: 9pt, y: 5.5pt),
        radius: (right: 4pt, left: 1pt),
      )[
        #grid(
          columns: (auto, 1fr, auto),
          column-gutter: 5pt,
          align: horizon,
          text(size: 9.8pt, weight: "bold", fill: navy)[#name],
          text(size: 8.1pt, weight: "semibold", fill: accent)[#tag],
          box(fill: tint, inset: (x: 5.5pt, y: 1.8pt), radius: 3pt, mono(stats, size: 7.9pt, color: accent)),
        )
        #v(1.2mm)
        #text(size: 8.6pt, fill: slate)[#desc]
      ]

      #stack(
        dir: ttb,
        spacing: 2.3mm,
        method-strip(
          "LoRA (FP16)",
          "Additive Low-Rank · Mergeable",
          [Adds $Delta W = (alpha / r) B A$ ($r=8, alpha=16$) to `{q,k,v,o}` on dense FP16 base; zero serving tax once merged. LR `2e-4`.],
          "0.12–0.14% · 2.18–3.69M",
          cobalt,
          bg-cobalt,
        ),
        method-strip(
          "QLoRA (4-bit)",
          "Quantized Low-Rank · NF4",
          [Same `r=8` LoRA on 4-bit NF4 double-quantized weights; dequantizes weights to FP16 on-the-fly during matmuls. LR `2e-4`.],
          "0.12–0.14% · 2.18–3.69M",
          cobalt,
          bg-cobalt,
        ),
        method-strip(
          "IA³ (4-bit)",
          "Multiplicative Rescaling",
          [Learns 3 elementwise scaling vectors per block ($l_k, l_v, l_"ff"$) multiplying attention & FFN activations. LR `1e-3`.],
          "0.013–0.017% · 265–415K",
          teal,
          bg-teal,
        ),
        method-strip(
          "Prompt Tuning",
          "Input-Space Soft Prefix",
          [Prepends 20 learnable virtual tokens to input embeddings (`seq=532`); touches zero internal layers or hooks. LR `3e-2`.],
          "0.001–0.002% · 31–41K",
          teal,
          bg-teal,
        ),
        method-strip(
          "AdaLoRA (4-bit)",
          "Adaptive SVD Pruning",
          [SVD updates ($P Lambda Q$, $r_"init"=12$) pruned every 10 steps (`t=200..1000`) by sensitivity scores to mean rank $macron(r)=8$. LR `2e-4`.],
          "0.18–0.21% · 3.27–5.53M",
          slate,
          rgb("#F1F5F9"),
        ),
      )
    ],
    // Right: Real Programmatically Generated Footprint Chart
    [
      #box(
        width: 100%,
        fill: white,
        stroke: 0.7pt + bd-light,
        inset: 6pt,
        radius: 5pt,
      )[
        #align(center, image("figures/slide5_adapter_scale.png", height: 79mm))
      ]
      #v(2.5mm)
      #box(
        width: 100%,
        fill: navy,
        inset: (x: 10pt, y: 6.5pt),
        radius: 4pt,
      )[
        #text(size: 8.7pt, fill: white)[
          *Setting the Stage:* Does `90×` more adapter storage buy proportionally higher accuracy—or can ultra-compact adapters keep pace?
        ]
      ]
    ],
  )
]

#pagebreak()

// =============================================================================
// SLIDE 6 — ACCURACY RESULTS
// =============================================================================
#content-slide(
  "06",
  "Accuracy Results",
  "100% Rank-Invariant: LoRA > QLoRA > IA³ > Prompt Tuning > AdaLoRA > Base",
  subtitle: "Held-out Dolly-15k test set (n = 1,501, greedy decoding). Identical ordering across both scales and all 6 quality metrics.",
  headline-size: 17.5pt,
)[
  // Main programmatic 3-panel accuracy figure
  #box(
    width: 100%,
    fill: white,
    stroke: 0.7pt + bd-light,
    inset: (x: 5pt, y: 4pt),
    radius: 5pt,
  )[
    #align(center, image("figures/slide6_accuracy.png", height: 71mm))
  ]

  #v(3mm)
  #let acc-card(title, metric, body, accent, tint) = box(
    width: 100%,
    height: 31mm,
    fill: tint,
    stroke: (left: 3pt + accent, rest: 0.6pt + bd-light),
    inset: (x: 9pt, y: 6.5pt),
    radius: (right: 4pt, left: 1pt),
  )[
    #text(size: 9.6pt, weight: "bold", fill: navy)[#title]
    #h(4pt)
    #mono(metric, size: 8.2pt, color: accent)
    #v(1.6mm)
    #text(size: 8.6pt, fill: navy)[#body]
  ]

  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 4.5mm,
    acc-card(
      "FP16 LoRA Wins Every Metric",
      "· 0.8920 F1 / 5.11 PPL",
      [3B LoRA gains *+0.0160* BERTScore F1, *+0.0864* ROUGE-L (`0.3697`), and *-0.82* PPL over Base. 4-bit QLoRA trails by just `-0.0014` F1 and `+0.14` PPL.],
      cobalt,
      bg-cobalt,
    ),
    acc-card(
      "Backbone Scale > Adapter Size",
      "· 3B PT > 1.5B LoRA",
      [3B Prompt Tuning (`41K` params, *5.32 PPL*) beats 1.5B LoRA (`2.18M` params, *5.60 PPL*) despite *53×* fewer weights. Largest gains appear in classification (+0.27 F1).],
      teal,
      bg-teal,
    ),
    acc-card(
      "Why AdaLoRA Ranked Last",
      "· q/o pruned to r=3.5–4.5",
      [Global pruning pins `k/v` near `r = 12.0` while starving `q/o` down to `r = 3.53–4.50`, shrinking final adapter capacity by *12.4–13.5%* despite highest cost.],
      slate,
      bg-subtle,
    ),
  )
]

#pagebreak()

// =============================================================================
// SLIDE 7 — EFFICIENCY RESULTS
// =============================================================================
#content-slide(
  "07",
  "Efficiency Results",
  "FP16 LoRA Avoids 4-Bit Dequant Tax; IA³ & Prompt Tuning Win Storage",
  subtitle: "Measured end-to-end on single NVIDIA Tesla T4 GPUs (14.56 GiB VRAM): latency Pareto frontier & 3-epoch training wall time.",
  headline-size: 18pt,
)[
  // Main programmatic 2-panel efficiency figure
  #box(
    width: 100%,
    fill: white,
    stroke: 0.7pt + bd-light,
    inset: (x: 5pt, y: 4pt),
    radius: 5pt,
  )[
    #align(center, image("figures/slide7_efficiency.png", height: 71mm))
  ]

  #v(3mm)
  #let eff-card(title, metric, body, accent, tint) = box(
    width: 100%,
    height: 31mm,
    fill: tint,
    stroke: (left: 3pt + accent, rest: 0.6pt + bd-light),
    inset: (x: 9pt, y: 6.5pt),
    radius: (right: 4pt, left: 1pt),
  )[
    #text(size: 9.6pt, weight: "bold", fill: navy)[#title]
    #h(4pt)
    #mono(metric, size: 8.2pt, color: accent)
    #v(1.6mm)
    #text(size: 8.6pt, fill: navy)[#body]
  ]

  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 4.5mm,
    eff-card(
      "4-Bit NF4 Dequantization Tax",
      "· 1.31–1.49× faster",
      [T4 lacks native 4-bit Tensor Cores. FP16 LoRA trains faster (*3.62h / 5.22h* vs. QLoRA *5.40h / 6.83h*) and cuts latency *30–32%* (*4.16s* vs. *5.94s* on 3B).],
      cobalt,
      bg-cobalt,
    ),
    eff-card(
      "Fastest Serving",
      "· 3.91s / 15.5 tok/s (3B)",
      [Prompt Tuning adds zero internal hooks—delivering fastest decoding (*2.89s / 19.8 tok/s* on 1.5B; *59%* faster than QLoRA 3B). Peak VRAM stays *7.25–9.15 GiB*.],
      teal,
      bg-teal,
    ),
    eff-card(
      "100 × 3B Adapters",
      "· 15.7 MB vs. 1.41 GB",
      [100 task adapters require *1.41 GB* (LoRA/QLoRA), *159 MB* (IA³ — retains *85–90%* of QLoRA gain, `8.9×` smaller), or just *15.7 MB* (Prompt Tuning, `90×` smaller).],
      navy,
      bg-subtle,
    ),
  )
]

#pagebreak()

// =============================================================================
// SLIDE 8 — TAKEAWAYS
// =============================================================================
#content-slide(
  "08",
  "Takeaways",
  "Practical Decision Guide: Which PEFT Method Should You Pick?",
  subtitle: "Match your hardware and deployment constraint to the Pareto-optimal paradigm—no single method dominates every axis.",
)[
  #let guide-card(badge, method, when, proof, accent, tint) = box(
    width: 100%,
    fill: tint,
    stroke: (left: 3.5pt + accent, rest: 0.6pt + bd-light),
    inset: (x: 10pt, y: 7.5pt),
    radius: (right: 5pt, left: 1pt),
  )[
    #grid(
      columns: (auto, 1fr),
      column-gutter: 6pt,
      align: horizon,
      pill(badge, fg: white, bg: accent),
      text(size: 10.8pt, weight: "bold", fill: navy)[#method],
    )
    #v(2.2mm)
    #text(size: 9.3pt, weight: "semibold", fill: navy)[#when]
    #v(1.2mm)
    #text(size: 8.8pt, fill: slate)[#proof]
  ]

  // Top row: 2 Quality Champions (Cobalt)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 5mm,
    guide-card(
      "PEAK QUALITY",
      "Choose FP16 LoRA",
      "Default choice whenever the base model fits in FP16 VRAM.",
      [Ranks \#1 on every metric (`0.8920` F1 / `5.11` PPL), trains `1.3–1.5×` faster than QLoRA, and merges losslessly for zero inference overhead.],
      cobalt,
      bg-cobalt,
    ),
    guide-card(
      "TIGHT VRAM",
      "Choose QLoRA (4-bit)",
      "When GPU memory forces 4-bit base quantization on larger LLMs.",
      [Preserves `99.8%` of LoRA's BERTScore F1 (`0.8906` vs `0.8920` on 3B) inside \~8.4 GiB peak VRAM, trading off T4 dequantization latency.],
      cobalt,
      bg-subtle,
    ),
  )

  #v(3.5mm)
  // Middle row: 3 Efficiency & Safeguard Choices (Teal + Slate)
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 4.5mm,
    guide-card(
      "BEST BALANCE",
      "Choose IA³",
      "Highest quality-per-MB for multi-adapter systems.",
      [Captures `85–90%` of QLoRA's ROUGE-L gain at `1.0–1.6 MB` (`8.9×` smaller) while training `16–27%` faster and decoding `25–31%` faster.],
      teal,
      bg-teal,
    ),
    guide-card(
      "ULTRA-COMPACT",
      "Choose Prompt Tuning",
      "Extreme multi-tenant scale & lowest serving latency.",
      [Only `0.12–0.16 MB` (`90×` smaller than LoRA) with fastest greedy decoding (`3.91s` / `15.5 tok/s` on 3B) and zero internal hooks.],
      teal,
      bg-teal,
    ),
    guide-card(
      "CAUTION",
      "Guard AdaLoRA Pruning",
      "Avoid unconstrained global sensitivity rank budgets.",
      [Add per-projection rank floors so `q/o` projections aren't starved (`r=3.5–4.5`); otherwise fixed-rank LoRA/QLoRA dominates on speed & quality.],
      slate,
      bg-subtle,
    ),
  )

  #v(4mm)
  // Bottom Golden Rule Banner
  #box(
    width: 100%,
    fill: navy,
    inset: (x: 12pt, y: 8pt),
    radius: 5pt,
  )[
    #grid(
      columns: (auto, 1fr),
      column-gutter: 10pt,
      align: horizon,
      pill("GOLDEN RULE", fg: navy, bg: white),
      text(size: 9.8pt, fill: white)[
        *Scale the frozen backbone first:* Upgrading `1.5B → 3B` delivers larger perplexity gains than multiplying adapter parameters by *53×* on the smaller model.
      ],
    )
  ]
]

#pagebreak()

// =============================================================================
// SLIDE 9 — THANK YOU
// =============================================================================
#block(width: 100%, height: 100%, fill: navy, inset: (x: 17mm, top: 14mm, bottom: 10mm))[
  #grid(
    columns: (38mm, 18mm, 1fr),
    column-gutter: 2.5mm,
    box(width: 100%, height: 3pt, fill: cobalt, radius: 1.5pt),
    box(width: 100%, height: 3pt, fill: teal, radius: 1.5pt),
    [],
  )

  #v(13mm)
  #align(center)[
    #text(size: 9.2pt, weight: "bold", tracking: 0.18em, fill: teal)[END OF PRESENTATION]
    #v(3mm)
    #text(size: 40pt, weight: "bold", fill: white, tracking: -0.02em)[Thank You]
    #v(2.5mm)
    #text(size: 14.5pt, fill: rgb("#CBD5E1"))[Questions & Discussion]

    #v(8.5mm)
    #box(
      fill: rgb("#162033"),
      stroke: 1pt + cobalt,
      inset: (x: 18pt, y: 8.5pt),
      radius: 6pt,
    )[
      #text(size: 8.2pt, weight: "bold", tracking: 0.14em, fill: slate)[CODE, BRANCHES & FULL BENCHMARK ARTIFACTS]
      #v(2mm)
      #link("https://github.com/ryx9/peft-bench/")[#mono("https://github.com/ryx9/peft-bench/", size: 12pt, color: rgb("#93C5FD"))]
    ]

    #v(9mm)
    #line(length: 76%, stroke: 0.6pt + rgb("#334155"))
    #v(4.5mm)
    #text(size: 9.6pt, fill: rgb("#E2E8F0"))[
      *Rizwan Abdullah* #mono("(BSAI23004)", size: 8.6pt, color: slate)  ·  *Aurangzeb Imran Ayubi* #mono("(BSAI23021)", size: 8.6pt, color: slate)  ·  *Emmanuel Ilyas* #mono("(BSAI23032)", size: 8.6pt, color: slate)
    ]
    #v(1.8mm)
    #text(size: 9.6pt, fill: rgb("#E2E8F0"))[
      *Umer Siddiqui* #mono("(BSAI23038)", size: 8.6pt, color: slate)  ·  *Syed Agha Ali Shah Kirmani* #mono("(BSAI23064)", size: 8.6pt, color: slate)
    ]
  ]

  #place(bottom + left)[
    #text(size: 8pt, fill: slate)[Benchmarking Different PEFT Models · Untuned Qwen2.5-1.5B & Qwen2.5-3B]
  ]
  #place(bottom + right)[
    #mono("09 / 09", size: 8.3pt, color: slate)
  ]
]
