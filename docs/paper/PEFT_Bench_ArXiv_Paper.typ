// arXiv-styled two-column research paper compiled to PDF using New Computer Modern
// Mirrors docs/paper/main.tex identically for immediate local PDF viewing.

#set document(
  title: "Controlled Benchmarking of Parameter-Efficient Fine-Tuning Methods on Untuned Qwen2.5 Language Models",
  author: ("Rizwan Abdullah", "Aurangzeb Imran Ayubi", "Emmanuel Ilyas", "Umer Siddiqui", "Syed Agha Ali Shah Kirmani"),
)

#set page(
  paper: "us-letter",
  margin: (top: 0.72in, bottom: 0.75in, left: 0.70in, right: 0.70in),
  columns: 2,
  numbering: "1",
  number-align: center + bottom,
)

#set columns(gutter: 0.24in)

#set text(
  font: "New Computer Modern",
  size: 9.4pt,
  fill: black,
  lang: "en",
)

#show math.equation: set text(font: "New Computer Modern Math", size: 9.4pt)
#set math.equation(numbering: "(1)")
#set par(justify: true, leading: 0.56em, first-line-indent: 1.0em, spacing: 0.55em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(0.95em, weak: true)
  set text(size: 11.2pt, weight: "bold")
  set par(first-line-indent: 0pt)
  block(breakable: false)[#counter(heading).display() #h(0.45em) #it.body]
  v(0.38em, weak: true)
}

#show heading.where(level: 2): it => {
  v(0.75em, weak: true)
  set text(size: 9.8pt, weight: "bold")
  set par(first-line-indent: 0pt)
  block(breakable: false)[#counter(heading).display() #h(0.4em) #it.body]
  v(0.28em, weak: true)
}

#show figure.caption: it => {
  set text(size: 8.2pt)
  set par(justify: true, leading: 0.50em, first-line-indent: 0pt)
  it
}

#show link: set text(fill: rgb("#1d4ed8"))
#show raw: set text(font: "DejaVu Sans Mono", size: 8.2pt)

// Booktabs-styled academic table helper
#let booktabs(columns: auto, align: auto, header, ..rows) = {
  set text(size: 7.8pt)
  table(
    columns: columns,
    align: align,
    inset: (x: 4.2pt, y: 3.1pt),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt + black } else if y == 1 { 0.55pt + black } else { none },
      bottom: if y == rows.pos().len() { 1.0pt + black } else { none },
    ),
    table.header(..header.map(h => strong(h))),
    ..rows.pos().flatten(),
  )
}

// =========================================================================
// FULL-WIDTH ARXIV TITLE + ABSTRACT BLOCK
// =========================================================================
#place(
  top + center,
  scope: "parent",
  float: true,
  {
    set par(first-line-indent: 0pt)
    line(length: 100%, stroke: 1.4pt + black)
    v(0.45em)
    align(center)[
      #text(size: 16.2pt, weight: "bold")[
        Controlled Benchmarking of Parameter-Efficient Fine-Tuning Methods on Untuned Qwen2.5 Language Models
      ]
    ]
    v(0.45em)
    line(length: 100%, stroke: 0.55pt + black)
    v(0.65em)
    align(center)[
      #text(size: 9.8pt, weight: "bold")[
        Rizwan Abdullah#text(weight: "regular", size: 8.5pt)[ (BSAI23004)] #h(1.0em)
        Aurangzeb Imran Ayubi#text(weight: "regular", size: 8.5pt)[ (BSAI23021)] #h(1.0em)
        Emmanuel Ilyas#text(weight: "regular", size: 8.5pt)[ (BSAI23032)] \
        #v(0.18em)
        Umer Siddiqui#text(weight: "regular", size: 8.5pt)[ (BSAI23038)] #h(1.0em)
        Syed Agha Ali Shah Kirmani#text(weight: "regular", size: 8.5pt)[ (BSAI23064)]
      ]
      #v(0.32em)
      #text(size: 8.8pt)[
        Code, Configurations, and Evaluation Artifacts:
        #link("https://github.com/ryx9/peft-bench/")[`https://github.com/ryx9/peft-bench/`]
      ]
    ]
    v(0.75em)
    pad(x: 0.38in)[
      #set text(size: 8.7pt)
      #set par(justify: true, leading: 0.52em, first-line-indent: 0pt)
      *Abstract.* Adapting pretrained Large Language Models (LLMs) to open-domain instruction following under single-GPU memory constraints ($15$ GiB VRAM) requires Parameter-Efficient Fine-Tuning (PEFT). Yet cross-method comparisons remain fragmented across incompatible base checkpoints, prompt formats, and hardware budgets. We present a controlled empirical benchmark of five distinct PEFT paradigms—LoRA (FP16), QLoRA (4-bit NF4), IA#super[3], Prompt Tuning, and AdaLoRA—evaluated on untuned `Qwen2.5-1.5B` and `Qwen2.5-3B` base models treated as frozen black-box backbones over `databricks-dolly-15k` ($n = 1,501$ held-out test instructions) on single NVIDIA Tesla T4 GPUs. Across both scales and every evaluated quality metric (BERTScore F1, ROUGE-1/2/L, response-only loss, and perplexity), all five methods exhibit a strictly invariant hierarchy: $"LoRA" > "QLoRA" > "IA"^3 > "Prompt Tuning" > "AdaLoRA" > "Untuned Base"$. Dense FP16 LoRA achieves the highest overall quality on both scales, peaking on 3B at $0.8920$ BERTScore F1 ($+0.0160$ over base), $0.3697$ ROUGE-L ($+0.0864$), and $5.11$ perplexity ($-0.82$), while avoiding Turing-era 4-bit dequantization overhead ($1.31 times$–$1.49 times$ faster training and $1.43 times$–$1.47 times$ lower latency than QLoRA). Conversely, IA#super[3] captures $85%$–$90%$ of QLoRA's lexical gain with $8.9 times$ smaller adapters ($1.02$–$1.59$ MB), and Prompt Tuning achieves $71 times$–$90 times$ weight compression ($0.12$–$0.16$ MB) alongside the lowest decoding latency ($2.89$ s / $3.91$ s). Finally, inspecting AdaLoRA's learned rank masks shows that global sensitivity pruning concentrates rank on key/value projections ($r approx 11.9$–$12.0$) while pruning query/output projections ($r approx 3.5$–$4.5$), reducing final adapter capacity by $12.4%$–$13.5%$ and explaining its underperformance despite higher compute cost.
    ]
    v(0.85em)
  }
)

// =========================================================================
// 1. INTRODUCTION
// =========================================================================
= Introduction

Full-parameter supervised fine-tuning (SFT) of billion-parameter Large Language Models demands storing full-precision weights, gradients, and first/second-order optimizer moments for every parameter, rapidly exceeding the $15$ GiB memory envelope of widely available academic and cloud accelerators such as the NVIDIA Tesla T4. Parameter-Efficient Fine-Tuning (PEFT) eliminates this barrier by freezing the pretrained backbone and optimizing a compact task-specific parameterization—typically $0.001%$ to $0.21%$ of total model weights—optionally paired with 4-bit weight quantization @hu2022lora @dettmers2023qlora.

Despite rapid adoption, PEFT families inject adaptation capacity through fundamentally different structural mechanisms: additive low-rank weight perturbations (LoRA @hu2022lora, QLoRA @dettmers2023qlora), adaptive singular-value rank allocation (AdaLoRA @zhang2023adalora), multiplicative activation rescaling (IA#super[3] @liu2022ia3), and continuous input-space virtual prompts (Prompt Tuning @lester2021prompttuning). Existing literature typically evaluates these methods across heterogeneous backbones, sequence lengths, prompt templates, and GPU generations, obscuring true quality–efficiency Pareto trade-offs.

To enable rigorous apples-to-apples comparison, we benchmark all five PEFT paradigms under a single unified protocol on _untuned_ `Qwen2.5-1.5B` and `Qwen2.5-3B` base models @qwen25—treated strictly as frozen black-box backbones—over the Databricks Dolly-15k instruction corpus @conover2023dolly. Evaluating untuned base checkpoints rather than instruction-tuned variants isolates genuine instruction adaptation from pre-existing alignment. Our primary contributions are:

#enum(
  indent: 0.4em,
  body-indent: 0.4em,
  spacing: 0.35em,
  [*Controlled Five-Method Multi-Scale Benchmark:* We evaluate LoRA, QLoRA, IA#super[3], Prompt Tuning, and AdaLoRA under identical data splits, response-only loss masking, optimization schedules, and greedy decoding across both 1.5B and 3B backbones, demonstrating complete cross-scale rank invariance across six generation and language-modeling metrics.],
  [*Quantifying the Quantization–Compute–Storage Pareto Frontier:* We measure end-to-end training wall-clock time, VRAM consumption, pure adapter weight footprints, and decoding latency on Tesla T4 hardware, quantifying both the NF4 dequantization tax relative to FP16 LoRA and the extreme multi-tenant efficiency of IA#super[3] and Prompt Tuning.],
  [*Empirical Diagnosis of Adaptive Rank Pruning:* We analyze AdaLoRA's final learned rank masks, showing that global sensitivity pruning over-allocates rank to key/value projections ($r approx 11.9$–$12.0$) while starving query/output projections ($r approx 3.5$–$4.5$), reducing final effective weight capacity despite higher training and serving overhead.],
)

// =========================================================================
// 2. PEFT ADAPTER ARCHITECTURES (DENSE PROSE, NO TABLE, BLACK-BOX BACKBONES)
// =========================================================================
= PEFT Adapter Architectures <sec:arch>

All five methods treat the frozen untuned `Qwen2.5-1.5B` ($1.54$B parameters) and `Qwen2.5-3B` ($3.09$B parameters) models @qwen25 as fixed black-box pretrained backbones, injecting adaptation exclusively through lightweight trainable parameterizations attached to standard attention/feed-forward projections or input embeddings.

*Additive Low-Rank Adaptation (LoRA and QLoRA).* Given a frozen linear projection $W_0 in RR^(d_"out" times d_"in")$, LoRA @hu2022lora constrains weight updates to a low-rank subspace:
$ h = W_0 x + alpha / r B A x, quad A in RR^(r times d_"in"), space B in RR^(d_"out" times r), $
with rank $r = 8$, scaling $alpha = 16$ ($alpha / r = 2$), adapter dropout $p = 0.05$, Kaiming initialization for $A$, and zero initialization for $B$ so optimization begins from the exact pretrained mapping. Applying this parameterization to attention projections ${W_q, W_k, W_v, W_o}$ across all backbone layers yields $2,179,072$ trainable parameters ($0.141%$ of dense base weights, $8.34$ MB pure adapter storage) on 1.5B and $3,686,400$ ($0.119%$, $14.10$ MB) on 3B. *LoRA* retains $W_0$ in dense FP16—permitting lossless post-training weight merging $W' = W_0 + (alpha / r) B A$ with zero inference latency overhead—whereas *QLoRA* @dettmers2023qlora stores $W_0$ in 4-bit NormalFloat (NF4) with double quantization of blockwise scaling constants ($"FP32" -> "FP8"$), dequantizing frozen weights on the fly to FP16 during matrix multiplication.

*Multiplicative Activation Rescaling (IA#super[3]).* Rather than modifying weight matrices additively, IA#super[3] @liu2022ia3 freezes the 4-bit NF4 backbone and learns three elementwise scaling vectors per block initialized to $bold(1)$: $l_k, l_v$ multiplying attention key and value activations, and $l_"ff"$ modulating feed-forward intermediate activations immediately prior to the down-projection:
$ K' = l_k dot.o K, quad V' = l_v dot.o V, quad h_"ff" = W_"down" (l_"ff" dot.o phi(x)). $
This parameterization requires only $265,216$ trainable parameters ($0.0172%$, $1.02$ MB) on 1.5B and $414,720$ ($0.0134%$, $1.59$ MB) on 3B—an $8.2 times$–$8.9 times$ reduction relative to LoRA and QLoRA.

*Input-Space Continuous Prompting (Prompt Tuning).* Prompt Tuning @lester2021prompttuning leaves all internal layers untouched over the 4-bit NF4 backbone and prepends a learnable continuous prefix $P in RR^(ell times d)$ of $ell = 20$ virtual tokens (text-initialized from task instructions) to embedded token sequences $E(x) in RR^(T times d)$, forming $[P; E(x)] in RR^((ell + T) times d)$ (effective context length $532$). This trains only $30,720$ parameters ($0.0020%$, $0.118$ MB) on 1.5B and $40,960$ ($0.0013%$, $0.157$ MB) on 3B ($71 times$–$90 times$ smaller than LoRA) while introducing zero internal per-layer hooks during decoding.

*Dynamic SVD Rank Allocation (AdaLoRA).* AdaLoRA @zhang2023adalora reparameterizes each attention update over ${W_q, W_k, W_v, W_o}$ on the 4-bit NF4 backbone in singular-value decomposition form:
$ Delta W = P Lambda Q, quad P in RR^(d_"out" times r_"init"), space Lambda = "diag"(lambda_1, ..., lambda_(r_"init")), $
regularized toward orthogonality via $gamma (norm(P^top P - I)_F^2 + norm(Q Q^top - I)_F^2)$ with $gamma = 0.5$. Starting from initial rank $r_"init" = 12$ ($3,269,952$ / $5,531,328$ trainable parameters), AdaLoRA tracks exponential moving averages of gradient–weight sensitivity scores per singular triplet and prunes low-importance triplets every $Delta T = 10$ steps between $t_"init" = 200$ and $t_"final" = 1000$ to match a global mean rank budget $overline(r) = 8$, producing pruned adapter weights of $7.31$ MB (1.5B) and $12.19$ MB (3B).

// =========================================================================
// 3. EXPERIMENTAL PROTOCOL
// =========================================================================
= Experimental Protocol <sec:exp>

*Dataset and Loss Formulation.* All runs train and evaluate on `databricks-dolly-15k` @conover2023dolly ($15,011$ human-authored instruction–response pairs spanning eight task categories), deterministically partitioned (`seed=2025`) into $12,009$ training ($2,136,350$ input tokens; $853,015$ response tokens), $1,501$ validation, and $1,501$ held-out test examples. Inputs are formatted with a fixed instruction–context–response template truncated at $512$ tokens; prompt and padding tokens are masked with $-100$ so cross-entropy loss is optimized exclusively over response tokens.

*Optimization and Hardware.* Every method trains for $3$ epochs ($2,253$ optimizer steps) with `seed=1`, micro-batch size $1$, gradient accumulation $16$ (effective batch size $16$), gradient checkpointing, and single NVIDIA Tesla T4 GPUs ($14.56$ GiB usable VRAM). LoRA, QLoRA, and AdaLoRA use `paged_adamw_8bit` at learning rate $2 times 10^(-4)$; IA#super[3] uses `paged_adamw_8bit` at $10^(-3)$; Prompt Tuning uses `adamw_torch` at $3 times 10^(-2)$, reflecting the higher learning-rate requirements of rescaling vectors and soft prompts @liu2022ia3 @lester2021prompttuning.

*Evaluation Metrics.* All checkpoints are evaluated on the aligned $1,501$-example test set using greedy decoding (`do_sample=False`, `batch_size=1`, `max_new_tokens=128`). Semantic fidelity is measured via `roberta-large` BERTScore F1 @zhang2020bertscore, lexical overlap via ROUGE-1/2/L @lin2004rouge, and probabilistic fit via response-only test cross-entropy loss and perplexity ($exp(cal(L))$). Deployment efficiency is profiled via pure adapter weight storage (excluding shared tokenizer files), peak allocated VRAM, 3-epoch wall-clock training time, mean per-example latency, and decoding throughput.

// =========================================================================
// 4. BENCHMARK RESULTS AND ANALYSIS
// =========================================================================
= Benchmark Results and Analysis <sec:results>

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig1_quality_scaling.png", width: 100%),
  caption: [Held-out test quality ($n = 1,501$) across untuned base checkpoints and all five PEFT families on `Qwen2.5-1.5B` and `Qwen2.5-3B`: (a) BERTScore F1, (b) ROUGE-L, and (c) response-only perplexity. Method ordering is strictly invariant across both scales and all three metrics, with FP16 LoRA ranking first and scaling from 1.5B to 3B uniformly improving every method.],
) <fig:quality>

#figure(
  placement: top,
  scope: "parent",
  kind: table,
  caption: [Held-out test set generation quality and language modeling metrics ($n = 1,501$, greedy decoding, `max_new_tokens=128`). Bold denotes the best score per model scale; $Delta$ reports absolute improvement over the corresponding untuned base model.],
  booktabs(
    columns: (0.46fr, 1.32fr, 0.85fr, 0.72fr, 0.74fr, 0.74fr, 0.85fr, 0.86fr, 0.74fr, 0.82fr),
    align: (center, left, right, right, right, right, right, right, right, right),
    ([Scale], [Method], [BERTScore F1], [$Delta$ BERT], [ROUGE-1], [ROUGE-2], [ROUGE-L], [$Delta$ ROUGE-L], [Test Loss], [Perplexity]),
    [1.5B], [Untuned Base], [0.8782], [—], [0.3689], [0.1739], [0.2840], [—], [—], [—],
    [1.5B], [*LoRA (FP16)*], [*0.8882*], [*+0.0100*], [*0.4209*], [*0.2415*], [*0.3553*], [*+0.0713*], [*1.7229*], [*5.6007*],
    [1.5B], [QLoRA (4-bit)], [0.8874], [+0.0092], [0.4173], [0.2371], [0.3503], [+0.0664], [1.7563], [5.7912],
    [1.5B], [IA#super[3] (4-bit)], [0.8846], [+0.0064], [0.4085], [0.2286], [0.3419], [+0.0580], [1.7675], [5.8563],
    [1.5B], [Prompt Tuning (4-bit)], [0.8829], [+0.0047], [0.3977], [0.2143], [0.3273], [+0.0433], [1.7759], [5.9055],
    [1.5B], [AdaLoRA (4-bit)], [0.8824], [+0.0042], [0.3887], [0.2054], [0.3199], [+0.0359], [1.7877], [5.9757],
    table.hline(stroke: 0.45pt + rgb("#94a3b8")),
    [3B], [Untuned Base], [0.8760], [—], [0.3751], [0.1822], [0.2834], [—], [1.7792], [5.9249],
    [3B], [*LoRA (FP16)*], [*0.8920*], [*+0.0160*], [*0.4398*], [*0.2575*], [*0.3697*], [*+0.0864*], [*1.6303*], [*5.1056*],
    [3B], [QLoRA (4-bit)], [0.8906], [+0.0146], [0.4310], [0.2498], [0.3628], [+0.0794], [1.6571], [5.2440],
    [3B], [IA#super[3] (4-bit)], [0.8887], [+0.0127], [0.4216], [0.2400], [0.3511], [+0.0677], [1.6637], [5.2789],
    [3B], [Prompt Tuning (4-bit)], [0.8856], [+0.0096], [0.4106], [0.2286], [0.3401], [+0.0567], [1.6706], [5.3152],
    [3B], [AdaLoRA (4-bit)], [0.8851], [+0.0091], [0.4024], [0.2194], [0.3332], [+0.0498], [1.6817], [5.3749],
  )
) <tab:quality>

== Generation Quality and Cross-Scale Invariance

@tab:quality and @fig:quality summarize held-out quality across all ten PEFT runs and both untuned baselines. Every PEFT method decisively adapts untuned Qwen2.5 checkpoints into instruction-following assistants, shifting generations from verbose continuations ($57.5$–$65.5$ words) to concise responses ($39.3$–$45.0$ words) and lifting ROUGE-L by $+0.0359$ to $+0.0864$.

*Strict Rank Invariance.* A striking empirical result is that the five-method quality ordering is $100%$ invariant across both model scales and all six evaluation metrics (BERTScore F1, ROUGE-1, ROUGE-2, ROUGE-L, test loss, and perplexity):
$ "LoRA" &> "QLoRA" > "IA"^3 \
         &> "Prompt Tuning" > "AdaLoRA" > "Base". $
Dense FP16 *LoRA* achieves the highest quality on both 1.5B ($0.8882$ BERTScore F1, $0.3553$ ROUGE-L, $5.60$ PPL) and 3B ($0.8920$ BERTScore F1, $0.3697$ ROUGE-L, $5.11$ PPL—reducing perplexity by $0.82$ below the untuned 3B baseline). Comparing LoRA directly against rank-matched 4-bit *QLoRA* isolates the exact accuracy cost of NF4 quantization: $-0.0008$ to $-0.0014$ BERTScore F1, $-0.0050$ to $-0.0069$ ROUGE-L, and $+0.0268$ to $+0.0334$ nats of test loss ($+0.14$ to $+0.19$ PPL).

*Backbone Scaling vs. Adapter Capacity.* Doubling the frozen backbone from 1.5B to 3B improves every PEFT method by $+0.0027$ to $+0.0041$ BERTScore F1, $+0.0092$ to $+0.0144$ ROUGE-L, and $-0.093$ to $-0.106$ nats of loss. Notably, 3B *Prompt Tuning* ($40,960$ trainable parameters, $1.6706$ test loss / $5.32$ PPL) achieves substantially lower perplexity than 1.5B *LoRA* ($2.18$M parameters, $1.7229$ loss / $5.60$ PPL), demonstrating that scaling frozen backbone capacity can yield larger language-modeling gains than increasing adapter parameters by $53 times$ on a smaller model.

== Compute, Storage, and Latency Pareto Trade-Offs

#figure(
  placement: top,
  scope: "parent",
  kind: table,
  caption: [Parameter footprint, pure adapter weight size (excluding shared tokenizer files), peak allocated VRAM, 3-epoch training wall-clock time, training throughput, mean greedy inference latency, and decoding speed on single NVIDIA Tesla T4 GPUs.],
  booktabs(
    columns: (0.48fr, 1.35fr, 0.90fr, 0.72fr, 0.75fr, 0.80fr, 0.78fr, 0.85fr, 0.75fr, 0.76fr),
    align: (center, left, right, right, right, right, right, right, right, right),
    ([Scale], [Method], [Trainable Params], [% Base], [Adapter (MB)], [Peak VRAM], [Train Time], [Train Speed], [Latency (ms)], [Decode (tok/s)]),
    [1.5B], [LoRA (FP16)], [2,179,072], [0.141%], [8.34], [9.15 GiB], [*3.62 h*], [*491.7*], [3,331], [17.58],
    [1.5B], [QLoRA (4-bit)], [2,179,072], [0.141%], [8.34], [7.36 GiB], [5.40 h], [329.6], [4,902], [12.04],
    [1.5B], [IA#super[3] (4-bit)], [265,216], [0.017%], [1.02], [*7.35 GiB*], [3.92 h], [454.3], [3,646], [15.77],
    [1.5B], [Prompt Tuning], [*30,720*], [*0.0020%*], [*0.12*], [7.60 GiB], [3.67 h], [485.6], [*2,891*], [*19.75*],
    [1.5B], [AdaLoRA (4-bit)], [3,269,952], [0.212%], [7.31], [7.36 GiB], [7.05 h], [252.5], [4,644], [11.55],
    table.hline(stroke: 0.45pt + rgb("#94a3b8")),
    [3B], [LoRA (FP16)], [3,686,400], [0.119%], [14.10], [*7.25 GiB*], [5.22 h], [341.3], [4,164], [—],
    [3B], [QLoRA (4-bit)], [3,686,400], [0.119%], [14.10], [8.38 GiB], [6.83 h], [260.6], [5,937], [9.74],
    [3B], [IA#super[3] (4-bit)], [414,720], [0.013%], [1.59], [8.35 GiB], [5.75 h], [309.8], [4,781], [12.17],
    [3B], [Prompt Tuning], [*40,960*], [*0.0013%*], [*0.16*], [8.61 GiB], [*5.17 h*], [*344.7*], [*3,910*], [*15.47*],
    [3B], [AdaLoRA (4-bit)], [5,531,328], [0.179%], [12.19], [8.38 GiB], [9.26 h], [192.3], [6,355], [9.08],
  )
) <tab:efficiency>

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig2_pareto_frontiers.png", width: 100%),
  caption: [Efficiency Pareto frontiers across all ten PEFT runs: (a) held-out BERTScore F1 versus pure adapter weight size (log MB), and (b) held-out BERTScore F1 versus mean greedy generation latency (s). Dash-dot curves trace the 3B Pareto frontier formed by Prompt Tuning, IA#super[3], and LoRA.],
) <fig:pareto>

#figure(
  placement: bottom,
  scope: "parent",
  image("figures/fig3_training_and_time.png", width: 100%),
  caption: [(a) Smoothed training loss trajectories across $2,253$ optimizer steps ($3$ epochs) on `Qwen2.5-3B`, and (b) 3-epoch wall-clock training time on single Tesla T4 GPUs for 1.5B and 3B.],
) <fig:training>

@tab:efficiency and @fig:pareto–@fig:training detail hardware, storage, and latency efficiency across all methods. Three systems-level regimes emerge:

*The 4-Bit NF4 Dequantization Tax.* Because Turing-architecture Tesla T4 GPUs lack native 4-bit Tensor Core instructions, NF4 on-the-fly dequantization introduces substantial runtime overhead. Comparing dense FP16 LoRA against 4-bit QLoRA reveals that LoRA trains $1.49 times$ faster on 1.5B ($3.62$ h vs. $5.40$ h) and $1.31 times$ faster on 3B ($5.22$ h vs. $6.83$ h), while cutting mean inference latency by $32%$ on 1.5B ($3,331$ ms vs. $4,902$ ms) and $30%$ on 3B ($4,164$ ms vs. $5,937$ ms). Consequently, whenever the backbone fits in FP16 memory, standard LoRA strictly Pareto-dominates QLoRA on quality, training speed, and serving latency (@fig:pareto b).

*Multi-Tenant Storage and Latency Champions.* On the storage Pareto frontier (@fig:pareto a), *Prompt Tuning* ($0.12$–$0.16$ MB), *IA#super[3]* ($1.02$–$1.59$ MB), and *LoRA* ($8.34$–$14.10$ MB) define the entire 3B optimal envelope. Storing $100$ task-specific 3B adapters requires $1.41$ GB for LoRA/QLoRA, $159$ MB for IA#super[3], and only $15.7$ MB for Prompt Tuning. Because Prompt Tuning injects zero internal per-layer forward hooks, it achieves the fastest decoding of any method ($2,891$ ms / $19.75$ tok/s on 1.5B; $3,910$ ms / $15.47$ tok/s on 3B, $59%$ faster than QLoRA 3B). Meanwhile, IA#super[3] offers the strongest balanced trade-off, retaining $85%$–$90%$ of QLoRA's ROUGE-L gain while training $16%$–$27%$ faster and decoding $25%$–$31%$ faster than QLoRA.

*Convergence Regimes.* @fig:training a tracks step-wise training dynamics on 3B. High-capacity additive adapters (LoRA, QLoRA) reach their lowest validation loss at Epoch 2 (step $1,502$) before exhibiting a minor Epoch-3 rebound ($+0.005$ to $+0.008$ nats), whereas lower-capacity methods (IA#super[3], Prompt Tuning, AdaLoRA) decrease monotonically across all $3$ epochs without overfitting.

== Task-Category Sensitivity

Decomposing test performance across the eight Dolly-15k categories reveals where PEFT adaptation concentrates its gains. Format-constrained and context-grounded tasks drive the overwhelming majority of lexical improvement and method separation: on 1.5B `classification` ($n = 197$), Token-F1 climbs from $0.3007$ (Base) to $0.5721$ (LoRA, $+0.2714$) and $0.5581$ (QLoRA), versus $0.5055$ (IA#super[3]), $0.4592$ (Prompt Tuning), and $0.4119$ (AdaLoRA). Similar separation appears in `information_extraction` ($+0.0944$ peak gain), `closed_qa` ($+0.0728$ to $+0.0907$), and `summarization` ($+0.0401$ to $+0.0528$). In contrast, on factual and open-ended categories (`open_qa`, `brainstorming`) where knowledge resides primarily in frozen pretrained weights, low-perturbation IA#super[3] ties or slightly exceeds QLoRA ($0.2711$ vs. $0.2701$ on 3B `open_qa`; $0.2159$ vs. $0.2091$ on 3B `brainstorming`).

== AdaLoRA Adaptive Rank Allocation

Despite starting with $50%$ more trainable parameters ($r_"init" = 12$) and incurring the highest training cost ($7.05$ h / $9.26$ h, $1.31 times$–$1.36 times$ slower than QLoRA) and highest inference latency ($6,355$ ms on 3B), AdaLoRA ranked last among PEFT methods at both scales. Inspecting AdaLoRA's final learned binary rank masks across all layers exposes a strong projection-level imbalance (@fig:adalora).

#figure(
  image("figures/fig4_adalora_ranks.png", width: 100%),
  caption: [Mean ($plus.minus$ SD across layers) final SVD rank allocated by AdaLoRA to each attention projection. Global sensitivity pruning pins `k_proj` and `v_proj` near $r_"init" = 12$ while pruning `q_proj` and `o_proj` down to $r = 3.53$–$4.50$.],
) <fig:adalora>

Rather than distributing capacity evenly around the target budget $overline(r) = 8$, AdaLoRA's global sensitivity threshold pins almost every key and value projection near the upper bound—averaging $r = 11.96$ (`k_proj`) and $11.86$ (`v_proj`) on 1.5B, and $12.00$ (`k_proj`) and $11.97$ (`v_proj`) on 3B—while aggressively pruning `q_proj` and `o_proj` down to $r = 4.00$ / $4.18$ on 1.5B and $3.53$ / $4.50$ on 3B. Although global mean rank remains $overline(r) = 8.00$, shifting $approx 4$ rank units away from `q_proj`/`o_proj` into `k_proj`/`v_proj` reduces final pure adapter weight size by $12.4%$–$13.5%$ relative to fixed-rank LoRA/QLoRA ($7.31$ vs. $8.34$ MB on 1.5B; $12.19$ vs. $14.10$ MB on 3B) and leaves query and output projections severely under-parameterized. Projection-normalized importance scoring or per-module rank floors are therefore advisable when applying AdaLoRA in practice.

// =========================================================================
// 5. CONCLUSION
// =========================================================================
= Conclusion

We presented a controlled multi-scale benchmark of LoRA, QLoRA, IA#super[3], Prompt Tuning, and AdaLoRA on untuned `Qwen2.5-1.5B` and `Qwen2.5-3B` models under single-T4 hardware constraints. Our results establish a strictly scale- and metric-invariant quality hierarchy ($"LoRA" > "QLoRA" > "IA"^3 > "Prompt Tuning" > "AdaLoRA" > "Base"$) and delineate clear practical guidelines: (1) choose *FP16 LoRA* for peak quality, mergeable zero-overhead serving, and fastest low-rank training whenever VRAM permits; (2) choose *QLoRA* when 4-bit base quantization is mandatory to fit larger backbones; (3) choose *IA#super[3]* for the highest quality-per-megabyte balance ($1.0$–$1.6$ MB); (4) choose *Prompt Tuning* for extreme multi-tenant compression ($0.12$–$0.16$ MB) and minimal inference latency; and (5) apply per-projection rank safeguards rather than unconstrained global *AdaLoRA* pruning.

// =========================================================================
// 6. AUTHOR CONTRIBUTIONS
// =========================================================================
= Author Contributions

Each contributor independently fine-tuned and evaluated one PEFT method across both untuned `Qwen2.5-1.5B` and `Qwen2.5-3B` checkpoints under the shared protocol: *Rizwan Abdullah* (`BSAI23004`, QLoRA), *Aurangzeb Imran Ayubi* (`BSAI23021`, LoRA), *Emmanuel Ilyas* (`BSAI23032`, IA#super[3]), *Umer Siddiqui* (`BSAI23038`, AdaLoRA), and *Syed Agha Ali Shah Kirmani* (`BSAI23064`, Prompt Tuning). Distinct Git branches are maintained for all methods in #link("https://github.com/ryx9/peft-bench/")[`https://github.com/ryx9/peft-bench/`] to isolate method-specific implementations, configurations, and evaluation artifacts.

#v(0.5em)
#show heading.where(level: 1): it => {
  v(0.95em, weak: true)
  set text(size: 11.2pt, weight: "bold")
  set par(first-line-indent: 0pt)
  block(breakable: false)[#it.body]
  v(0.38em, weak: true)
}
#set text(size: 8.1pt)
#bibliography("references.bib", title: "References", style: "ieee")
