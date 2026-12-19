// Comprehensive PEFT Benchmark & Comparative Analysis Report
// Compiled with Typst 0.15+:
//   typst compile --root .. docs/ANALYSIS_REPORT.typ docs/PEFT_Benchmark_Analysis_Report.pdf

#let navy = rgb("#0f2942")
#let slate = rgb("#334155")
#let muted = rgb("#64748b")
#let accent = rgb("#0284c7")
#let teal = rgb("#0f766e")
#let amber = rgb("#b45309")
#let crimson = rgb("#b91c1c")
#let bg-light = rgb("#f8fafc")
#let bg-tint = rgb("#f1f5f9")
#let border-col = rgb("#cbd5e1")

#set document(
  title: "Comprehensive PEFT Benchmark & Comparative Analysis Report",
  author: "ryx9/peft-bench Team",
)

#set page(
  paper: "a4",
  margin: (top: 19mm, bottom: 18mm, left: 16mm, right: 16mm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(font: "Noto Sans", size: 7.8pt, fill: muted)
      #grid(
        columns: (1fr, auto),
        align: (left, right),
        [PEFT Benchmark & Comparative Analysis — Qwen2.5-1.5B & 3B on Dolly-15k],
        [`ryx9/peft-bench`],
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
      [Consolidated Multi-Branch Evaluation · Zero QLoRA Duplication Verified],
      [Page #counter(page).display("1 of 1", both: true)],
    )
  },
)

#set text(
  font: "Libertinus Serif",
  size: 9.8pt,
  fill: rgb("#0f172a"),
  lang: "en",
)
#set par(justify: true, leading: 0.62em, spacing: 0.72em)

#show heading.where(level: 1): it => {
  v(10pt, weak: true)
  block(breakable: false)[
    #set text(font: "Noto Sans", size: 12.5pt, weight: "bold", fill: navy)
    #it
    #v(-4pt)
    #line(length: 100%, stroke: 1pt + accent.lighten(45%))
  ]
  v(4pt)
}

#show heading.where(level: 2): it => {
  v(8pt, weak: true)
  block(breakable: false)[
    #set text(font: "Noto Sans", size: 10.3pt, weight: "bold", fill: slate)
    #it
  ]
  v(2pt)
}

#show heading.where(level: 3): it => {
  v(5pt, weak: true)
  block(breakable: false)[
    #set text(font: "Noto Sans", size: 9.4pt, weight: "bold", fill: navy)
    #it
  ]
}

#show raw.where(block: false): it => box(
  fill: bg-tint,
  inset: (x: 3pt, y: 0pt),
  outset: (y: 1.5pt),
  radius: 2pt,
  text(font: "DejaVu Sans Mono", size: 8pt, fill: navy, it.text),
)

// Helper: callout box
#let callout(title, body, col: accent, bg: rgb("#f0f9ff")) = block(
  width: 100%,
  fill: bg,
  stroke: (left: 3pt + col, top: 0.5pt + col.lighten(60%), right: 0.5pt + col.lighten(60%), bottom: 0.5pt + col.lighten(60%)),
  radius: (right: 4pt),
  inset: (x: 10pt, y: 8pt),
  breakable: false,
)[
  #text(font: "Noto Sans", size: 8.8pt, weight: "bold", fill: col)[#title]
  #v(2pt)
  #set text(size: 9pt)
  #set par(justify: false, leading: 0.56em)
  #body
]

// Helper: styled academic table
#let styled-table(columns: auto, align: left, header-cells, ..rows) = {
  set text(font: "Noto Sans", size: 7.7pt)
  set par(justify: false, leading: 0.45em)
  table(
    columns: columns,
    align: align,
    inset: (x: 4.5pt, y: 4.2pt),
    stroke: (x, y) => (
      top: if y == 0 { 1.2pt + navy } else if y == 1 { 0.8pt + navy } else { 0.4pt + border-col },
      bottom: 0.4pt + border-col,
    ),
    fill: (x, y) => if y == 0 { navy } else if calc.odd(y) { white } else { bg-light },
    table.header(..header-cells.map(c => text(fill: white, weight: "bold", c))),
    ..rows,
  )
}

// Helper: figure block
#let fig-block(path, num, caption, width: 100%) = block(
  width: 100%,
  breakable: false,
  inset: (y: 4pt),
)[
  #align(center)[
    #box(stroke: 0.5pt + border-col, radius: 3pt, clip: true)[
      #image(path, width: width)
    ]
  ]
  #v(2pt)
  #set text(font: "Noto Sans", size: 8pt, fill: slate)
  #set par(justify: false, leading: 0.48em)
  *Figure #num:* #caption
]

// =========================================================================
// TITLE HEADER BANNER
// =========================================================================
#block(
  width: 100%,
  fill: navy,
  radius: 6pt,
  inset: (x: 16pt, y: 14pt),
)[
  #text(font: "Noto Sans", size: 8pt, weight: "bold", fill: rgb("#7dd3fc"), tracking: 0.8pt)[
    MULTI-BRANCH BENCHMARK & COMPARATIVE EVALUATION REPORT
  ]
  #v(4pt)
  #text(font: "Noto Sans", size: 17.5pt, weight: "bold", fill: white)[
    Parameter-Efficient Fine-Tuning (PEFT) Benchmark
  ]
  #v(2pt)
  #text(font: "Noto Sans", size: 10pt, fill: rgb("#e2e8f0"))[
    Evaluating LoRA, QLoRA, IA#super[3], AdaLoRA, and Prompt Tuning on Untuned Qwen2.5-1.5B & Qwen2.5-3B over Databricks Dolly-15k
  ]
  #v(8pt)
  #line(length: 100%, stroke: 0.5pt + rgb("#334155"))
  #v(5pt)
  #set text(font: "Noto Sans", size: 7.7pt, fill: rgb("#cbd5e1"))
  #set par(justify: false, leading: 0.5em)
  #grid(
    columns: (1fr, 1.15fr, 1.05fr),
    column-gutter: 10pt,
    row-gutter: 4pt,
    [#text(fill: white, weight: "bold")[Repository:] ryx9/peft-bench],
    [#text(fill: white, weight: "bold")[Dataset:] Dolly-15k (12,009 / 1,501 / 1,501)],
    [#text(fill: white, weight: "bold")[Hardware:] NVIDIA Tesla T4 (14.56 GiB)],
    [#text(fill: white, weight: "bold")[Backbones:] Qwen2.5-1.5B & 3B (Base)],
    [#text(fill: white, weight: "bold")[Decoding:] Greedy (n = 1,501, max_new = 128)],
    [#text(fill: white, weight: "bold")[Deduplication:] QLoRA Verified (n = 1/model)],
  )
]

#v(8pt)

// 4-Card KPI Strip
#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  gutter: 7pt,
  ..((
    ("Best 1.5B Quality", "0.8882", "LoRA FP16 (+0.0100 F1)", accent),
    ("Best 3B Evaluated", "0.8906", "QLoRA 4-bit (+0.0146 F1)", teal),
    ("Smallest Adapter", "0.12 MB", "Prompt Tuning (71–90× less)", amber),
    ("Fastest Inference", "19.8 tok/s", "PT 1.5B · 15.5 tok/s (3B)", navy),
  ).map(((lbl, val, sub, col)) => block(
    width: 100%,
    fill: bg-light,
    stroke: (top: 2.2pt + col, left: 0.5pt + border-col, right: 0.5pt + border-col, bottom: 0.5pt + border-col),
    radius: 4pt,
    inset: (x: 8pt, y: 7pt),
  )[
    #text(font: "Noto Sans", size: 7.3pt, fill: muted)[#lbl]
    #v(2pt)
    #text(font: "Noto Sans", size: 13pt, weight: "bold", fill: col)[#val]
    #v(1pt)
    #text(font: "Noto Sans", size: 7pt, fill: slate)[#sub]
  ]))
)

#v(4pt)

= 1. Executive Summary

This report consolidates and benchmarks all five Parameter-Efficient Fine-Tuning (PEFT) methods pushed across separate unmerged team branches of `ryx9/peft-bench`, alongside the shared untuned base checkpoints, on a single controlled instruction-tuning task (`databricks/databricks-dolly-15k`, held-out test set $n = 1,501$, greedy decoding, single NVIDIA Tesla T4 GPUs).

All run artifacts were organized under `artifacts/runs/` with strict deduplication: the duplicate copy of `artifacts/runs/qlora/` carried on `origin/feat/ia3` was verified byte-for-byte identical to `origin/master` and excluded, `origin/lora-feat`'s non-standard root checkpoint directories were normalized into `artifacts/runs/lora/`, and multi-hundred-MB binary `checkpoint/` and `trainer/` directories on `origin/adalora` were excluded. Every consolidated benchmark run passes JSON Schema validation (`schemas/metrics.schema.json`), shares the exact dataset split SHA-256 (`0ca4b57d...`), and matches down to the single token (`2,136,350` training tokens).

*Headline Findings:*
+ *Universal Improvement Over Untuned Base:* Every PEFT method shifts base models from verbose 58–66 word continuations to concise 39–45 word instruction-following responses (`+0.0042` to `+0.0146` BERTScore F1; `+0.0359` to `+0.0794` ROUGE-L; up to `+0.2714` Token-F1 on `classification`).
+ *Quality Leaders:* On *1.5B*, *LoRA (FP16)* leads every quality metric (`0.8882` BERTScore F1, `0.3553` ROUGE-L, `1.7229` test loss / `5.6007` PPL) while training `1.49×` faster and inferring `1.46×` faster than 4-bit QLoRA (`+1.79 GiB` peak allocated VRAM). On *3B*, among fully evaluated methods, *QLoRA (4-bit)* ranks \#1 (`0.8906` / `0.3628` / `1.6571`), followed closely by *IA#super[3]* (`0.8887` / `0.3511` / `1.6637`). *LoRA (FP16) 3B* completed 3-epoch training (`5.22 h`, final validation loss `1.5073`), but its held-out test evaluation is still *pending*.
+ *Efficiency Sweet Spot — IA#super[3] (4-bit):* Using `8.2×–8.9×` fewer parameters (`265K` / `415K`, `1.02–1.59 MB` pure adapter weights), IA#super[3] retains 85–90% of QLoRA's ROUGE-L gain and 70–87% of its BERTScore gain while training 28–38% faster and inferring 24–31% faster.
+ *Extreme Storage & Latency Champion — Prompt Tuning (4-bit):* With only `30,720` / `40,960` trainable parameters (`0.118–0.157 MB` pure weights — `71×–90×` smaller than LoRA/QLoRA), Prompt Tuning achieves the fastest greedy inference (`19.75` / `15.47 tok/s`), fastest 3B training (`5.17 h`), and beats AdaLoRA at both scales.
+ *Mechanistic Discovery — AdaLoRA GQA Rank Starvation:* Despite costing the most wall-clock time (`7.05 h` / `9.26 h`) and slowest inference (`11.55` / `9.08 tok/s`), AdaLoRA ranked 5th of 5 on quality. Its final `rank_pattern` shows that Qwen2.5's Grouped-Query Attention (GQA, 2 KV heads) biased AdaLoRA to pin narrow `k_proj`/`v_proj` at `r = 11.86–12.00` while starving square `q_proj`/`o_proj` down to `r = 3.53–4.50`.

= 2. Problem Statement & Research Questions

Full-parameter Supervised Fine-Tuning (SFT) of 1.5B–3B decoder-only Large Language Models requires holding model weights, gradients, and optimizer states in GPU memory—exceeding the `14.56 GiB` (`14,912 MiB`) VRAM envelope of accessible consumer and academic GPUs such as the Tesla T4. Parameter-Efficient Fine-Tuning (PEFT) resolves this by freezing the base weights (optionally quantized to 4-bit NormalFloat, NF4) and updating only `0.001%–0.4%` of task-specific parameters.

Because literature evaluations vary widely across datasets, prompt templates, base checkpoints, and GPUs, direct comparison across PEFT families is notoriously difficult. This benchmark evaluates *five distinct PEFT paradigms*—additive low-rank updates (*LoRA* and *QLoRA*), adaptive SVD rank pruning (*AdaLoRA*), multiplicative activation rescaling (*IA#super[3]*), and continuous input-space soft prompts (*Prompt Tuning*)—under a single shared protocol adapting *untuned base models* (`Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-3B`) to `databricks/databricks-dolly-15k`. Using untuned base checkpoints isolates genuine instruction-following adaptation from pre-existing Instruct alignment.

*Research Questions:*
- *RQ1 (Adaptation Quality):* How effectively does each PEFT method adapt untuned 1.5B and 3B models relative to their own base baselines ($Delta = "Adapter" - "Base"$)?
- *RQ2 (Model Scale Interaction):* How do quality, held-out perplexity, and method rankings shift when scaling the frozen backbone from 1.5B to 3B?
- *RQ3 (Training Cost & Memory):* What are the wall-clock time, throughput, and peak VRAM trade-offs across FP16 dense vs 4-bit NF4 PEFT methods on 15 GB T4 GPUs?
- *RQ4 (Deployment Footprint & Inference Speed):* How do pure adapter weight sizes (excluding shared tokenizer files) and greedy decoding speed compare across architectures?
- *RQ5 (Task-Category & Qualitative Behavior):* Which Dolly instruction categories drive PEFT gains, where do methods diverge, and what failure modes persist?

= 3. Branch Consolidation, Deduplication Audit & Experimental Controls

== 3.1 Multi-Branch Provenance & Deduplication Verification

#styled-table(
  columns: (1.2fr, 0.72fr, 1.55fr, 1.38fr, 1.75fr),
  align: (left, left, left, left, left),
  ([Remote Branch], [Method], [Source Path], [Consolidated Path], [Deduplication & Hygiene Action]),
  [`origin/master` (`5edc1ce`)], [Base + *QLoRA*], [`artifacts/runs/{base,qlora}/`], [`artifacts/runs/{base,qlora}/`], [Retained as canonical single source (`n=1` per model)],
  [`origin/lora-feat` (`95a4264`)], [*LoRA (FP16)*], [`1.5B_model_checkpoint/` \ `3B_model_checkpoints/`], [`artifacts/runs/lora/` \ `qwen25-{15b,3b}-lora-seed-1/`], [Normalized layout; renamed `train_log.json` → `.jsonl`; 3B eval pending],
  [`origin/feat/ia3` (`df65518`)], [*IA#super[3] (4-bit)*], [`artifacts/runs/ia3/` \ *(+ dup `qlora/`)*], [`artifacts/runs/ia3/`], [Verified `git diff` on `qlora/` is *empty*; imported *only* `ia3/`],
  [`origin/adalora` (`b1c0402`)], [*AdaLoRA (4-bit)*], [`artifacts/runs/adalora/`], [`artifacts/runs/adalora/`], [Imported lightweight JSON/JSONL only; excluded `checkpoint/`, `trainer/`],
  [`origin/feat/prompt-tuning` (`5681f0d`)], [*Prompt Tuning*], [`artifacts/runs/prompt_tuning/`], [`artifacts/runs/prompt_tuning/`], [Imported lightweight JSON/JSONL metrics & predictions cleanly],
)

#v(3pt)
#callout(
  "Automated Deduplication & Control Parity Check",
  [
    Running `qlora_bench.reporting.aggregate()` over the consolidated tree verified: *5 methods* (`adalora`, `ia3`, `lora`, `prompt_tuning`, `qlora`) + *2 untuned baselines*; *QLoRA benchmark runs = 2* (zero duplication); *0 compatibility warnings*; identical split manifest SHA-256 `0ca4b57d6b39d03eec71aad582af5807cb22a54e8ba7ca91767614faed637a52`; identical 169-byte prompt template (`657306f3e16f`); identical tokenization (`2,136,350` train / `853,015` response / `266,584` val tokens); and identical `1,501` aligned test instructions across all 11 prediction files. All runs used Tesla T4 GPUs (`14,912 MiB`), `transformers 5.24.1`, `peft 0.22.0`, 3 epochs (`2,253` steps), effective batch size `16` (`micro_bs=1`, `grad_accum=16`), and `seed=1`.
  ],
  col: teal,
  bg: rgb("#f0fdfa"),
)

== 3.2 Key Comparability & Measurement Caveats

#styled-table(
  columns: (1.2fr, 1.0fr, 3.2fr),
  ([Caveat], [Affected Runs], [Impact & Analytical Normalization in This Report]),
  [*Pending 3B Eval*], [`qwen25-3b-lora-seed-1`], [Finished 3-epoch training (`5.22 h`, val loss `1.5073`), but `--mode eval` was not executed; held-out test metrics are `null` and reported as *Pending*.],
  [*Packed vs Dense Param %*], [4-bit runs vs LoRA FP16], [`bitsandbytes` NF4 packs two 4-bit weights per `uint8`, halving PyTorch's reported total parameter count (`0.89B` / `1.70B` vs true `1.544B` / `3.086B`). We report *unified % of true dense base parameters*.],
  [*Tokenizer Overhead in Size*], [QLoRA, LoRA, IA#super[3], AdaLoRA], [Four branches summed the full `checkpoint/` dir, adding `10.91–10.94 MB` of shared tokenizer files (`tokenizer.json`). Prompt Tuning counted only `adapter_model.safetensors` + `adapter_config.json`. We report *Pure Adapter MB* as primary alongside Full Checkpoint MB.],
  [*`eval_bs=2` Memory Override*], [`qwen25-3b-lora-seed-1`], [Lowered `per_device_eval_batch_size` from `8` to `2` to fit FP16 3B on T4, reducing peak allocated VRAM (`7.25 GiB`) below 1.5B LoRA (`9.15 GiB`) and 4-bit 3B runs.],
  [*Base 1.5B Missing Loss*], [`base-qwen25-15b`], [Predated response-loss and latency instrumentation; BERTScore and ROUGE ($n=1,501$) are complete, while loss/PPL/latency are `N/A`.],
  [*Session Resumes*], [QLoRA 1.5B (3×), IA#super[3] 3B (2×), AdaLoRA (5× each)], [Colab disconnections resumed from saved Trainer checkpoints; `accumulated_seconds` accurately sums active segments with minor reload overhead.],
)

= 4. Method-by-Method Architectural Summary

#styled-table(
  columns: (0.95fr, 1.65fr, 0.75fr, 1.15fr, 0.95fr, 0.95fr, 0.9fr),
  align: (left, left, left, left, right, right, right),
  ([Method], [Adaptation Mechanism], [Base Prec.], [Targets & LR], [Trainable Params (1.5B / 3B)], [Unified % Dense Base], [Pure Adapter (Full Ckpt) MB]),
  [*LoRA*], [Additive low-rank $Delta W = frac(alpha, r) B A$ ($r=8, alpha=16, d=0.05$)], [FP16 dense], [`q,k,v,o_proj`; `paged_adamw_8bit`, `2e-4`], [`2,179,072` / `3,686,400`], [`0.141%` / `0.119%`], [`8.34 / 14.10` (`19.25 / 25.01`)],
  [*QLoRA*], [Additive low-rank $Delta W$ ($r=8, alpha=16$) over NF4 base], [4-bit NF4 (DQ)], [`q,k,v,o_proj`; `paged_adamw_8bit`, `2e-4`], [`2,179,072` / `3,686,400`], [`0.141%` / `0.119%`], [`8.34 / 14.10` (`19.25 / 25.01`)],
  [*IA#super[3]*], [Elementwise learned scaling vectors ($l_k, l_v, l_"ff"$)], [4-bit NF4 (DQ)], [`k,v,down_proj`; `paged_adamw_8bit`, `1e-3`], [`265,216` / `414,720`], [`0.017%` / `0.013%`], [`1.02 / 1.59` (`11.93 / 12.50`)],
  [*Prompt Tuning*], [20 continuous virtual token embeddings prepended (len 532)], [4-bit NF4 (DQ)], [Input emb. (`20` tok); `adamw_torch`, `3e-2`], [*`30,720`* / *`40,960`*], [*`0.0020%`* / *`0.0013%`*], [*`0.12 / 0.16`* (`11.02 / 11.06`)],
  [*AdaLoRA*], [SVD $Delta W = P Lambda Q$ with dynamic pruning ($12 arrow.r 8$)], [4-bit NF4 (DQ)], [`q,k,v,o_proj`; `paged_adamw_8bit`, `2e-4`], [`3,269,952` / `5,531,328` *(init)*], [`0.212%` / `0.179%` *(init)*], [`7.31 / 12.19` *(pruned)*],
)

= 5. Quantitative Benchmark Results (Held-Out Test Set, $n = 1,501$)

== 5.1 Qwen2.5-1.5B Generation Quality & Held-Out Loss

#styled-table(
  columns: (0.4fr, 1.25fr, 0.78fr, 0.78fr, 0.75fr, 0.75fr, 0.72fr, 0.72fr, 0.72fr, 0.72fr, 0.6fr),
  align: (center, left, right, right, right, right, right, right, right, right, right),
  ([\#], [Method], [BERT F1], [$Delta$BERT], [ROUGE-L], [$Delta$RL], [ROUGE-1], [ROUGE-2], [Test Loss], [PPL], [Words]),
  [—], [Untuned Base 1.5B], [0.8782], [—], [0.2840], [—], [0.3689], [0.1739], [N/A], [N/A], [57.5],
  [*1*], [*LoRA (FP16)*], [*0.8882*], [*+0.0100*], [*0.3553*], [*+0.0713*], [*0.4209*], [*0.2415*], [*1.7229*], [*5.6007*], [43.2],
  [*2*], [QLoRA (4-bit)], [0.8874], [+0.0092], [0.3503], [+0.0664], [0.4173], [0.2371], [1.7563], [5.7912], [43.7],
  [*3*], [IA#super[3] (4-bit)], [0.8846], [+0.0064], [0.3419], [+0.0580], [0.4085], [0.2286], [1.7675], [5.8563], [42.6],
  [*4*], [Prompt Tuning (4-bit)], [0.8829], [+0.0047], [0.3273], [+0.0433], [0.3977], [0.2143], [1.7759], [5.9055], [42.6],
  [*5*], [AdaLoRA (4-bit)], [0.8824], [+0.0042], [0.3199], [+0.0359], [0.3887], [0.2054], [1.7877], [5.9757], [39.3],
)

== 5.2 Qwen2.5-3B Generation Quality & Held-Out Loss

#styled-table(
  columns: (0.4fr, 1.25fr, 0.78fr, 0.78fr, 0.75fr, 0.75fr, 0.72fr, 0.72fr, 0.85fr, 0.85fr, 0.6fr),
  align: (center, left, right, right, right, right, right, right, right, right, right),
  ([\#], [Method], [BERT F1], [$Delta$BERT], [ROUGE-L], [$Delta$RL], [ROUGE-1], [ROUGE-2], [Test Loss ($Delta$)], [PPL ($Delta$)], [Words]),
  [—], [Untuned Base 3B], [0.8760], [—], [0.2834], [—], [0.3751], [0.1822], [1.7792], [5.9249], [65.5],
  [*1*], [*QLoRA (4-bit)*], [*0.8906*], [*+0.0146*], [*0.3628*], [*+0.0794*], [*0.4310*], [*0.2498*], [*1.6571* (-0.122)], [*5.2440* (-0.681)], [43.1],
  [*2*], [IA#super[3] (4-bit)], [0.8887], [+0.0127], [0.3511], [+0.0677], [0.4216], [0.2400], [1.6637 (-0.116)], [5.2789 (-0.646)], [43.2],
  [*3*], [Prompt Tuning (4-bit)], [0.8856], [+0.0096], [0.3401], [+0.0567], [0.4106], [0.2286], [1.6706 (-0.109)], [5.3152 (-0.610)], [45.0],
  [*4*], [AdaLoRA (4-bit)], [0.8851], [+0.0091], [0.3332], [+0.0498], [0.4024], [0.2194], [1.6817 (-0.098)], [5.3749 (-0.550)], [43.1],
  [—], [LoRA (FP16)], [_Pending_], [_Pending_], [_Pending_], [_Pending_], [_Pending_], [_Pending_], [_val 1.5073_], [_Pending_], [—],
)

#fig-block(
  "../artifacts/reports/comparison/figures/01_quality_comparison_15b_vs_3b.png",
  1,
  [Held-out test quality comparison across all five PEFT methods and untuned base checkpoints on Dolly-15k ($n = 1,501$, greedy decoding). Rankings among the four 4-bit methods are strictly invariant across all metrics and both model scales.],
)

*Cross-Scale Insights (RQ1 & RQ2):* Scaling from 1.5B to 3B boosts every method by `+0.0027` to `+0.0041` BERTScore F1, `+0.0092` to `+0.0133` ROUGE-L, and `-0.099` to `-0.106` test loss. Notably, *3B Prompt Tuning* (`0.8856` BERTScore, `1.6706` loss, 40,960 params) surpasses *1.5B IA#super[3]* (`0.8846`, `1.7675`) and achieves far lower test perplexity than *1.5B LoRA* (`1.7229`)—confirming that backbone scale often yields larger language-modeling gains than additional adapter capacity on a smaller base model.

== 5.3 Per-Category Dolly-15k Task Breakdown (RQ5)

#styled-table(
  columns: (1.35fr, 0.4fr, 0.65fr, 0.65fr, 0.65fr, 0.65fr, 0.65fr, 0.65fr, 0.65fr, 0.65fr, 0.65fr, 0.65fr),
  align: (left, right, right, right, right, right, right, right, right, right, right, right),
  ([Dolly Category], [$n$], [Base 1.5B], [LoRA 1.5B], [QLoRA 1.5B], [IA#super[3] 1.5B], [PT 1.5B], [Ada 1.5B], [Base 3B], [QLoRA 3B], [IA#super[3] 3B], [PT 3B]),
  [`classification`], [197], [0.301], [*0.572*], [0.558], [0.506], [0.459], [0.412], [0.345], [*0.597*], [0.540], [0.503],
  [`info_extraction`], [148], [0.378], [0.452], [*0.473*], [0.439], [0.423], [0.400], [0.409], [*0.467*], [0.460], [0.426],
  [`closed_qa`], [191], [0.376], [*0.449*], [0.431], [0.426], [0.426], [0.413], [0.360], [*0.451*], [0.428], [0.422],
  [`summarization`], [136], [0.389], [0.432], [*0.441*], [0.430], [0.426], [0.407], [0.412], [*0.452*], [0.428], [0.438],
  [`open_qa`], [395], [0.260], [0.267], [0.259], [*0.269*], [0.263], [0.263], [0.236], [0.270], [*0.271*], [0.270],
  [`brainstorming`], [170], [0.187], [0.197], [*0.200*], [0.191], [0.189], [0.181], [0.192], [0.209], [*0.216*], [0.196],
  [`general_qa`], [210], [*0.268*], [0.262], [0.261], [0.257], [0.252], [0.249], [*0.278*], [0.263], [0.276], [0.261],
  [`creative_writing`], [54], [*0.272*], [0.240], [0.230], [0.236], [0.223], [0.218], [*0.250*], [0.249], [0.247], [0.244],
)

#fig-block(
  "../artifacts/reports/comparison/figures/04_per_category_dolly_heatmap.png",
  2,
  [Per-category Token-F1 across all 8 Dolly-15k categories (bold = best PEFT method per category). Format-constrained tasks (`classification`, `information_extraction`, `closed_qa`) drive the largest adaptation gains, whereas IA#super[3] leads open-ended knowledge tasks (`open_qa`, `brainstorming`) on 3B.],
)

= 6. Resource Efficiency & Pareto Frontier Analysis (RQ3 & RQ4)

#styled-table(
  columns: (0.48fr, 1.15fr, 0.85fr, 0.72fr, 1.05fr, 0.65fr, 0.72fr, 0.78fr, 0.68fr, 0.68fr),
  align: (center, left, right, right, right, right, right, right, right, right),
  ([Scale], [Method], [Train Params], [Pure MB], [Peak Alloc / Res (GiB)], [Train (h)], [Train tok/s], [Inf Lat (ms)], [TTFT (ms)], [Inf tok/s]),
  [1.5B], [*LoRA (FP16)*], [2,179,072], [8.34], [9.15 / 13.64], [*3.62*], [*491.7*], [3,331.0], [*68.7*], [17.58],
  [1.5B], [QLoRA (4-bit)], [2,179,072], [8.34], [7.36 / 12.68], [5.40], [329.6], [4,902.2], [100.0], [12.04],
  [1.5B], [IA#super[3] (4-bit)], [265,216], [1.02], [*7.35 / 12.24*], [3.92], [454.3], [3,645.9], [91.9], [15.77],
  [1.5B], [Prompt Tuning], [*30,720*], [*0.118*], [7.60 / 12.62], [3.67], [485.6], [*2,891.1*], [77.6], [*19.75*],
  [1.5B], [AdaLoRA (4-bit)], [3,269,952], [7.31], [7.36 / 12.39], [7.05], [252.5], [4,644.0], [104.3], [11.55],
  [3B], [Untuned Base 3B], [0], [0.00], [—], [—], [—], [5,408.4], [139.2], [16.06],
  [3B], [LoRA (FP16)], [3,686,400], [14.10], [*7.25 / 9.24*\*], [5.22], [341.3], [_Pending_], [_Pending_], [_Pending_],
  [3B], [QLoRA (4-bit)], [3,686,400], [14.10], [8.38 / 13.53], [6.83], [260.6], [5,937.4], [136.8], [9.74],
  [3B], [IA#super[3] (4-bit)], [414,720], [1.59], [8.35 / 13.14], [5.75], [309.8], [4,780.5], [127.9], [12.17],
  [3B], [Prompt Tuning], [*40,960*], [*0.157*], [8.61 / 13.93], [*5.17*], [*344.7*], [*3,910.0*], [*118.8*], [*15.47*],
  [3B], [AdaLoRA (4-bit)], [5,531,328], [12.19], [8.38 / 13.38], [9.26], [192.3], [6,355.1], [139.4], [9.08],
)
#text(font: "Noto Sans", size: 7.4pt, fill: muted)[\*LoRA 3B used `per_device_eval_batch_size=2` (vs HF default `8`), suppressing validation-pass VRAM spikes.]

#fig-block(
  "../artifacts/reports/comparison/figures/02_pareto_efficiency_frontiers.png",
  3,
  [Pareto frontiers plotting held-out BERTScore F1 against trainable parameters (log), pure adapter size (log MB), 3-epoch training hours, and greedy inference latency. Prompt Tuning, IA#super[3], LoRA (1.5B), and QLoRA (3B) span the Pareto front; AdaLoRA is strictly dominated across all four axes.],
  width: 96%,
)

#fig-block(
  "../artifacts/reports/comparison/figures/05_resource_cost_breakdown.png",
  4,
  [Compute, memory, inference speed, and pure storage breakdown across all five PEFT methods on Tesla T4 GPUs.],
  width: 96%,
)

*Key Efficiency Mechanisms:*
- *4-Bit Dequantization Tax:* On Turing-era Tesla T4 GPUs (no native FP4/BF16 Tensor Cores), NF4 on-the-fly dequantization makes 4-bit QLoRA `49%` slower to train and `46%` slower to infer than FP16 LoRA on 1.5B, and `31%` slower to train on 3B. When a model fits in FP16, LoRA dominates QLoRA on speed and quality.
- *Prompt Tuning's VRAM vs Speed Trade-off:* Prepending 20 virtual tokens lengthens sequences (`512 -> 532`), raising training VRAM by `+240–270 MiB` over QLoRA/IA#super[3]. At inference, however, Prompt Tuning adds *zero* per-layer adapter hooks, achieving `15.47 tok/s` on 3B—matching untuned Base 3B (`16.06 tok/s`) and running *59% faster than unmerged QLoRA 3B (`9.74 tok/s`)*.
- *Multi-Tenant Storage Compression:* Excluding the `10.91 MB` shared tokenizer, storing 100 task-specific 3B adapters takes `1.41 GB` for LoRA/QLoRA, `1.22 GB` for AdaLoRA, `159 MB` for IA#super[3], and just `15.7 MB` for Prompt Tuning.

= 7. Training & Validation Convergence Dynamics

#styled-table(
  columns: (0.5fr, 1.25fr, 0.85fr, 0.9fr, 0.9fr, 0.9fr, 1.8fr),
  align: (center, left, right, right, right, right, left),
  ([Scale], [Method], [Final Train], [Ep 1 Val (751)], [Ep 2 Val (1502)], [Ep 3 Val (2253)], [Convergence Regime]),
  [1.5B], [LoRA (FP16)], [1.7425], [1.7385], [*1.7320*], [1.7374], [Mild Epoch-3 rebound (`+0.0054`)],
  [1.5B], [QLoRA (4-bit)], [1.7544], [1.7724], [*1.7631*], [1.7676], [Mild Epoch-3 rebound (`+0.0045`)],
  [1.5B], [IA#super[3] (4-bit)], [1.8058], [1.7863], [1.7824], [*1.7820*], [Monotonic, nearly converged],
  [1.5B], [Prompt Tuning], [1.8331], [1.7976], [1.7930], [*1.7908*], [Monotonic (still improving)],
  [1.5B], [AdaLoRA (4-bit)], [1.8583], [1.8150], [1.8057], [*1.8028*], [Slowest convergence floor],
  [3B], [LoRA (FP16)], [1.6374], [1.5195], [*1.4995*], [1.5073], [Mild Ep-3 rebound (`+0.0078`)\*],
  [3B], [QLoRA (4-bit)], [1.6658], [1.6696], [*1.6654*], [1.6729], [Mild Ep-3 rebound (`+0.0075`)],
  [3B], [IA#super[3] (4-bit)], [1.6910], [1.6866], [1.6829], [*1.6828*], [Monotonic, converged],
  [3B], [Prompt Tuning], [1.7303], [1.6986], [1.6937], [*1.6912*], [Monotonic (still improving)],
  [3B], [AdaLoRA (4-bit)], [1.7496], [1.7148], [1.7054], [*1.7026*], [Slowest convergence floor],
)

#fig-block(
  "../artifacts/reports/comparison/figures/03_training_validation_curves.png",
  5,
  [Response-only training loss (5-step rolling mean) and per-epoch validation loss across all five methods. High-capacity additive adapters (LoRA, QLoRA) reach their validation minimum at Epoch 2, whereas lower-capacity methods improve monotonically across all 3 epochs.],
  width: 96%,
)

= 8. Mechanistic Deep Dive: Why AdaLoRA Underperformed on Qwen2.5

AdaLoRA uses an SVD parameterization ($Delta W = P Lambda Q$) with orthoregularization (`0.5`) and sensitivity-based rank pruning (`init_r=12 -> target_r=8`, `tinit=200`, `tfinal=1000`, `deltaT=10`). Yet it ranked *5th of 5* on quality while incurring `1.30×–1.36×` longer training (`7.05 h` / `9.26 h`). Inspecting `origin/adalora`'s committed `adapter_config.json` `rank_pattern` reveals the exact architectural cause:

#styled-table(
  columns: (0.95fr, 1.55fr, 1.2fr, 1.55fr, 1.2fr),
  align: (left, left, right, left, right),
  ([Projection], [1.5B Shape (Params / Rank)], [1.5B Final Rank $mu$ [Min–Max]], [3B Shape (Params / Rank)], [3B Final Rank $mu$ [Min–Max]]),
  [*`q_proj`* (square)], [`1536 × 1536` (`3,072` / r)], [*4.00* `[1–6]`], [`2048 × 2048` (`4,096` / r)], [*3.53* `[2–6]`],
  [*`o_proj`* (square)], [`1536 × 1536` (`3,072` / r)], [*4.18* `[2–6]`], [`2048 × 2048` (`4,096` / r)], [*4.50* `[2–9]`],
  [*`k_proj`* (GQA 2 KV)], [`256 × 1536` (`1,792` / r)], [*11.96* `[11–12]`], [`256 × 2048` (`2,304` / r)], [*12.00* `[12–12]`],
  [*`v_proj`* (GQA 2 KV)], [`256 × 1536` (`1,792` / r)], [*11.86* `[10–12]`], [`256 × 2048` (`2,304` / r)], [*11.97* `[11–12]`],
)

#fig-block(
  "../artifacts/reports/comparison/figures/06_adalora_gqa_rank_allocation.png",
  6,
  [Layer-by-layer final rank allocation learned by AdaLoRA on Qwen2.5-1.5B (28 layers) and Qwen2.5-3B (36 layers). Narrow GQA key/value projections saturate at rank 12 while square query/output projections are starved to rank 3.5–4.5.],
)

#callout(
  "Root Cause: GQA Per-Rank Parameter Asymmetry",
  [
    Because Qwen2.5 uses aggressive Grouped-Query Attention (`12Q:2KV` on 1.5B; `16Q:2KV` on 3B), `k_proj` and `v_proj` are 6×–8× narrower than `q_proj` and `o_proj`. Individual singular triplets in narrow KV matrices exhibit higher per-element gradient sensitivity, causing AdaLoRA's global importance threshold to pin KV projections at `r = 12` while starving the high-capacity square `q_proj`/`o_proj` matrices to `r = 3.5–4.5`. Shifting 4 rank units from square (`3,072–4,096` params/r) to rectangular (`1,792–2,304` params/r) projections *reduced net adapter weights by 12.4–13.5%* (`7.31` vs `8.34 MB`; `12.19` vs `14.10 MB`) despite identical mean rank `8.00`.
  ],
  col: crimson,
  bg: rgb("#fef2f2"),
)

= 9. Qualitative Side-by-Side Output Analysis

Inspecting aligned predictions across all 11 evaluated runs ($n = 1,501$) illustrates how numerical differences appear in practice:

- *Case 1 — Structured Multi-Entity Classification (`idx=165`, `classification`):* _"Classify each as either an amphibian, bird, or fish: salmon, trout, salamander, cardinal, owl, falcon, frog."_
  - *Untuned Base (1.5B & 3B):* Verbose preamble (_"Based on the given information, I can classify..."_) hits the 128-token cutoff (`0.241–0.246`).
  - *LoRA 1.5B, QLoRA 1.5B & 3B, IA#super[3] 1.5B & 3B:* Exact concise `Salmon: Fish / Trout: Fish / ...` (*Token-F1 = 1.000*).
  - *Prompt Tuning & AdaLoRA (1.5B & 3B):* *Factual misclassifications* — Prompt Tuning 1.5B labels salmon/trout as amphibians and falcon as a fish (`0.000`); AdaLoRA 1.5B labels frog as a bird (`0.000`) and 3B labels frog as a fish (`0.222`).
- *Case 2 — Scale Rescuing Low-Capacity Adapters (`idx=330`, `classification`):* _"Identify the bird from the list: Chough, Cough, Clough"_ (Ref: `Chough`). On 1.5B, only *LoRA* and *QLoRA* answer `Chough` (`1.000`), while IA#super[3], Prompt Tuning, and AdaLoRA hallucinate `Clough` (`0.000`). On 3B, *all four evaluated methods* correctly answer `Chough` (`1.000`).
- *Case 3 — Semantic vs Lexical Parity (`idx=422`, `open_qa`):* _"What is the name of Google's email service?"_ (Ref: `Gmail`). LoRA 1.5B, QLoRA 1.5B, PT 1.5B/3B, and IA#super[3] 3B answer `Gmail` (`1.000`), while Base, QLoRA 3B, and AdaLoRA answer _"Google's email service is called Gmail."_—factually right despite lower lexical overlap, reinforcing why BERTScore complements ROUGE-L.
- *Case 4 — Shared Failure Mode (`idx=3`, `classification`):* On an underspecified Dolly prompt missing its candidate list (_"Which of the following are movies with the actor Deepika Padukone?"_), *every* PEFT adapter under greedy decoding (`do_sample=False`, no repetition penalty) enters degenerate repetition loops (`Dangal 2, Dangal 3...`; `Padman 2, Padman 3...`).

#pagebreak()

= 10. Practical Decision Matrix, Threats to Validity & Next Steps

#styled-table(
  columns: (1.5fr, 1.05fr, 3.0fr),
  ([Scenario / Constraint], [Recommended Method], [Benchmark-Backed Justification]),
  [Maximum quality (fits in FP16)], [*LoRA (FP16)*], [Best 1.5B quality (`0.8882` BERTScore, `1.7229` loss), `1.49×` faster training & `1.46×` faster inference than QLoRA, mergeable for zero serving latency.],
  [Maximum quality under 15 GB VRAM], [*QLoRA (4-bit)*], [\#1 evaluated 3B quality (`0.8906` BERTScore, `0.3628` ROUGE-L, `5.244` PPL) comfortably inside T4 VRAM (`8.38 GiB` alloc) with default batch settings.],
  [Best quality-to-efficiency ratio], [*IA#super[3] (4-bit)*], [Retains ~87% of QLoRA's gain with `8.9×` fewer params (`1.59 MB`), 16–27% faster training, 25–31% faster inference, and top 3B `open_qa`/`brainstorming` scores.],
  [Multi-tenant / lowest latency], [*Prompt Tuning (4-bit)*], [`0.12–0.16 MB` per adapter (`71×–90×` smaller than LoRA), fastest greedy inference (`19.75 / 15.47 tok/s`), fastest 3B training (`5.17 h`).],
  [Default GQA attention tuning], [*Avoid AdaLoRA*], [Strictly dominated on quality, training hours, and latency by QLoRA, IA#super[3], and Prompt Tuning without GQA-aware importance normalization.],
)

== Threats to Validity & Actionable Next Steps

- *Threats to Validity:* (1) *Single seed (`seed=1`)* leaves cross-seed variance unmeasured; (2) *LoRA 3B test evaluation is pending*, making 3B FP16-vs-NF4 quality comparison provisional; (3) *Heterogeneous precision* (LoRA FP16 vs 4-bit NF4 peers) confounds adapter design with quantization; (4) *Automatic metrics* (BERTScore/ROUGE) approximate rather than replace human factual evaluation; (5) *Unmerged inference* reflects PEFT hook overhead rather than merged production serving latency.
- *Immediate Next Steps:*
  + Run `--mode eval` on the saved `qwen25-3b-lora-seed-1` checkpoint to complete the 10/10 held-out matrix and verify whether LoRA 3B's `1.5073` validation loss carries over to `batch_size=1` test evaluation.
  + Enable `load_best_model_at_end=True` (Epoch-2 checkpoint selection) for LoRA/QLoRA to prevent Epoch-3 overfitting and cut T4 training hours by ~33%.
  + Replicate top-tier methods (LoRA, QLoRA, IA#super[3]) across seeds `[1, 2, 3]` to establish confidence intervals, and optionally normalize AdaLoRA importance scores by parameter count per rank unit for GQA backbones.

#v(6pt)
#callout(
  "Reproducibility & Artifact Index",
  [
    - *Consolidated Run Artifacts (deduplicated):* `artifacts/runs/{base,qlora,lora,ia3,adalora,prompt_tuning}/`
    - *Registry & Combined Tables:* `artifacts/registry/runs.json`, `artifacts/registry/metrics.json`, `artifacts/registry/results.csv`
    - *Per-Method Auto-Reports:* `artifacts/reports/{qlora,lora,ia3,adalora,prompt_tuning}/report.md`
    - *Comparison Figures & Summary:* `artifacts/reports/comparison/figures/01..06_*.png`, `artifacts/reports/comparison/comparison_summary.json`
    - *Build Sources:* `scripts/generate_comparison_analysis.py`, `docs/ANALYSIS_REPORT.md`, `docs/ANALYSIS_REPORT.typ`
  ],
  col: navy,
  bg: bg-light,
)
