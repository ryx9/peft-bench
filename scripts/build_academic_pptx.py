#!/usr/bin/env python3
"""Build an ultra-clean, minimal-text, TrustLLM-inspired 10-slide PowerPoint deck (.pptx)
giving the presenter maximum independence while using the paper/report benchmark figures."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "slides" / "academic_figures"
PAPER_FIG_DIR = ROOT / "docs" / "paper" / "figures"
OUT_PPTX = ROOT / "docs" / "slides" / "PEFT_Benchmark_Presentation.pptx"

# --- TrustLLM-Inspired Crisp Light Palette ---
C_WHITE    = RGBColor(255, 255, 255)  # Pure white canvas (#FFFFFF)
C_PANEL    = RGBColor(248, 250, 252)  # Subtle light panel (#F8FAFC)
C_BLUE     = RGBColor(11, 83, 148)    # Royal Blue (#0B5394)
C_TEAL     = RGBColor(8, 115, 106)    # Teal (#08736A)
C_AMBER    = RGBColor(226, 136, 0)    # Warm Amber (#E28800)
C_AMBER_DK = RGBColor(145, 82, 0)     # Deep Amber (#915200)
C_CHARCOAL = RGBColor(31, 42, 54)     # Main Ink (#1F2A36)
C_SLATE    = RGBColor(83, 101, 118)   # Muted Ink (#536576)
C_RULE     = RGBColor(208, 218, 227)  # Hairline Divider (#D0DAE3)

# Soft Pastel Fills
C_BLUE_BG  = RGBColor(231, 240, 248)  # Ice Blue (#E7F0F8)
C_TEAL_BG  = RGBColor(230, 245, 241)  # Pale Teal (#E6F5F1)
C_SLATE_BG = RGBColor(237, 242, 246)  # Cool Mist (#EDF2F6)
C_AMBER_BG = RGBColor(255, 241, 219)  # Warm Cream (#FFF1DB)

FONT = "Arial"


def new_prs():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def set_slide_bg(slide, color=C_WHITE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def strip_shadow(shp):
    shp.shadow.inherit = False
    sp = shp._element
    spPr = sp.spPr
    for el in list(spPr.findall(qn("a:effectLst"))):
        spPr.remove(el)
    spPr.append(parse_xml('<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))
    style = sp.find(qn("p:style"))
    if style is not None:
        eff_ref = style.find(qn("a:effectRef"))
        if eff_ref is not None:
            eff_ref.set("idx", "0")


def add_rect(slide, x, y, w, h, fill_color=C_WHITE, border_color=None, border_pt=0.75):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill_color is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    if border_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    strip_shadow(shp)
    return shp


def add_accent_box(slide, x, y, w, h, fill_color=C_BLUE_BG, accent_color=C_BLUE, border_color=None):
    box = add_rect(slide, x, y, w, h, fill_color=fill_color, border_color=border_color, border_pt=0.75)
    if accent_color is not None:
        add_rect(slide, x, y, 0.065, h, fill_color=accent_color, border_color=None)
    return box


def add_textbox(slide, x, y, w, h, text="", size=14, bold=False, italic=False,
                color=C_CHARCOAL, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.20):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_bullet_list(slide, x, y, w, h, items, size=16.5, bold=False, color=C_CHARCOAL,
                    bullet_color=C_BLUE, space_after=14, line_spacing=1.25):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after if idx < len(items) - 1 else 0)
        rb = p.add_run()
        rb.text = "•  "
        rb.font.name = FONT
        rb.font.size = Pt(size)
        rb.font.bold = True
        rb.font.color.rgb = bullet_color

        rt = p.add_run()
        rt.text = item
        rt.font.name = FONT
        rt.font.size = Pt(size)
        rt.font.bold = bold
        rt.font.color.rgb = color
    return tb


def add_centered_picture(slide, img_path, cx, cy, cw, ch, pad_x=0.04, pad_y=0.04):
    pic = slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy))
    max_w = Inches(cw - 2 * pad_x)
    max_h = Inches(ch - 2 * pad_y)
    scale = min(max_w / pic.width, max_h / pic.height)
    pic.width = int(pic.width * scale)
    pic.height = int(pic.height * scale)
    pic.left = int(Inches(cx) + (Inches(cw) - pic.width) / 2)
    pic.top = int(Inches(cy) + (Inches(ch) - pic.height) / 2)
    return pic


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_edge_bars(slide):
    add_rect(slide, 0, 0, 13.333, 0.06, fill_color=C_BLUE)
    add_rect(slide, 0, 7.44, 13.333, 0.06, fill_color=C_AMBER)


def add_chrome(slide, slide_num, kicker, title, takeaway):
    """Ultra-clean, low-text slide header and crisp bottom takeaway strip."""
    set_slide_bg(slide, C_WHITE)
    add_edge_bars(slide)

    add_textbox(slide, 0.65, 0.30, 11.5, 0.26, kicker.upper(),
                size=11.0, bold=True, color=C_BLUE)
    add_textbox(slide, 0.65, 0.60, 12.0, 0.56, title,
                size=30.0, bold=True, color=C_CHARCOAL)

    # Bottom takeaway strip
    add_rect(slide, 0.65, 6.58, 12.033, 0.40, fill_color=C_BLUE)
    add_textbox(slide, 0.85, 6.58, 11.65, 0.40, takeaway,
                size=13.0, bold=True, color=C_WHITE, anchor=MSO_ANCHOR.MIDDLE)

    # Minimal slide number & repo
    add_textbox(slide, 0.65, 7.06, 8.0, 0.24, "github.com/ryx9/peft-bench",
                size=9.5, color=C_SLATE)
    add_textbox(slide, 11.80, 7.06, 0.88, 0.24, f"{slide_num:02d}",
                size=10.0, bold=True, color=C_SLATE, align=PP_ALIGN.RIGHT)


def set_cell_borders(cell, top=None, bottom="D0DAE3", left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag, col in [("lnT", top), ("lnB", bottom), ("lnL", left), ("lnR", right)]:
        existing = tcPr.find(qn(f"a:{tag}"))
        if existing is not None:
            tcPr.remove(existing)
        if col is None:
            ln = parse_xml(f'<a:{tag} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:noFill/></a:{tag}>')
        else:
            ln = parse_xml(
                f'<a:{tag} xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" w="9525">'
                f'<a:solidFill><a:srgbClr val="{col}"/></a:solidFill></a:{tag}>'
            )
        tcPr.append(ln)


# =============================================================================
# SLIDE 1 — TITLE & GROUP MEMBERS (CLEAN FULL-WIDTH, NO AT-A-GLANCE PANEL)
# =============================================================================
def build_slide_1(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, C_WHITE)
    add_edge_bars(slide)

    # Clean, airy full-width academic title block
    add_textbox(slide, 0.85, 1.05, 11.5, 0.30, "FINAL PRESENTATION",
                size=12.0, bold=True, color=C_BLUE)

    add_textbox(slide, 0.85, 1.48, 11.5, 1.70,
                "A Comparative Study of Parameter-Efficient\nFine-Tuning Methods for LLMs",
                size=38.0, bold=True, color=C_CHARCOAL, line_spacing=1.16)

    # Crisp Royal Blue highlight + subtle hairline divider
    add_rect(slide, 0.85, 3.38, 1.40, 0.055, fill_color=C_BLUE)
    add_rect(slide, 2.25, 3.40, 10.23, 0.015, fill_color=C_RULE)

    add_textbox(slide, 0.85, 3.74, 11.5, 0.28, "PROJECT TEAM",
                size=11.0, bold=True, color=C_SLATE)

    # Balanced 3 + 2 member grid across full width
    members = [
        ("Rizwan Abdullah", "BSAI23004", 0.85, 4.20),
        ("Aurangzeb Imran Ayubi", "BSAI23021", 4.78, 4.20),
        ("Emmanuel Ilyas", "BSAI23032", 8.71, 4.20),
        ("Umer Siddiqui", "BSAI23038", 0.85, 5.38),
        ("Syed Agha Ali Shah Kirmani", "BSAI23064", 4.78, 5.38),
    ]
    for name, roll, mx, my in members:
        add_rect(slide, mx, my + 0.05, 0.055, 0.62, fill_color=C_BLUE)
        add_textbox(slide, mx + 0.20, my, 3.65, 0.38, name, size=16.5, bold=True, color=C_CHARCOAL)
        add_textbox(slide, mx + 0.20, my + 0.40, 3.65, 0.30, roll, size=13.0, color=C_SLATE)

    # Minimal bottom repo reference
    add_textbox(slide, 0.85, 6.84, 8.0, 0.28, "github.com/ryx9/peft-bench",
                size=11.5, color=C_SLATE)

    add_notes(slide,
        "Welcome everyone and introduce the project title and all five group members. "
        "Mention that all code, branches, and benchmark artifacts are maintained at github.com/ryx9/peft-bench.")


# =============================================================================
# SLIDE 2 — WHY WE NEED PEFT & OUR OBJECTIVE
# =============================================================================
def build_slide_2(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 2,
        "Problem & Objective",
        "Why we need PEFT — and our objective",
        "Goal: a fair, apples-to-apples comparison of 5 PEFT methods on Dolly-15k.",
    )

    # Left card: WHY WE NEED PEFT
    add_accent_box(slide, 0.65, 1.66, 5.82, 4.46, fill_color=C_SLATE_BG, accent_color=C_SLATE)
    add_textbox(slide, 0.96, 1.94, 5.25, 0.32, "WHY WE NEED PEFT",
                size=12.5, bold=True, color=C_SLATE)
    add_rect(slide, 0.96, 2.36, 5.20, 0.015, fill_color=C_RULE)
    add_bullet_list(
        slide, 0.96, 2.74, 5.30, 3.10,
        [
            "Full fine-tuning exceeds a single 15 GiB GPU",
            "PEFT freezes base weights (< 0.2% trained)",
            "Published studies use different models & setups",
        ],
        size=16.5, bold=False, color=C_CHARCOAL, bullet_color=C_SLATE, space_after=28, line_spacing=1.25,
    )

    # Right card: OUR OBJECTIVE
    add_accent_box(slide, 6.86, 1.66, 5.82, 4.46, fill_color=C_BLUE_BG, accent_color=C_BLUE)
    add_textbox(slide, 7.17, 1.94, 5.25, 0.32, "OUR OBJECTIVE",
                size=12.5, bold=True, color=C_BLUE)
    add_rect(slide, 7.17, 2.36, 5.20, 0.015, fill_color=C_RULE)
    add_bullet_list(
        slide, 7.17, 2.74, 5.30, 3.10,
        [
            "Train 5 PEFT techniques on Dolly-15k",
            "Keep data, training & evaluation identical",
            "Compare quality, memory, size & speed",
        ],
        size=16.5, bold=True, color=C_CHARCOAL, bullet_color=C_BLUE, space_after=28, line_spacing=1.25,
    )

    add_notes(slide,
        "Explain the motivation and objective in plain words: "
        "Full fine-tuning of 1.5B–3B language models doesn't fit on a single 15 GiB GPU. "
        "PEFT fixes this by freezing the base model and updating less than 0.2% of parameters. "
        "Because existing papers test methods on different datasets and models, our objective is simple: "
        "train 5 PEFT methods on Dolly-15k under the exact same setup and compare them fairly across metrics.")


# =============================================================================
# SLIDE 3 — HOW OUR BENCHMARK WORKS
# =============================================================================
def build_slide_3(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 3,
        "Benchmark Workflow",
        "How our benchmark works",
        "One shared dataset, one training protocol, and one evaluation pipeline.",
    )

    # 4-stage horizontal pipeline
    stages = [
        ("01", "Frozen Base", "Qwen2.5-1.5B & 3B", "Untuned backbones", C_BLUE_BG, C_BLUE),
        ("02", "Dolly-15k", "15,011 prompts", "Same 80 / 10 / 10 split", C_SLATE_BG, C_SLATE),
        ("03", "5 PEFT Runs", "5 isolated branches", "3 epochs · same budget", C_TEAL_BG, C_TEAL),
        ("04", "Evaluation", "1,501 test prompts", "Quality & efficiency", C_AMBER_BG, C_AMBER_DK),
    ]

    sw = 2.74
    arrow_w = 0.358
    sx = 0.65
    sy = 1.72
    sh = 2.86

    for idx, (num, title, line1, line2, bg, acc) in enumerate(stages):
        # Card with crisp top accent bar
        add_rect(slide, sx, sy, sw, sh, fill_color=bg, border_color=C_RULE, border_pt=0.75)
        add_rect(slide, sx, sy, sw, 0.08, fill_color=acc)

        # Stage badge
        add_textbox(slide, sx + 0.20, sy + 0.24, sw - 0.40, 0.32, num,
                    size=13.0, bold=True, color=acc)
        add_textbox(slide, sx + 0.20, sy + 0.62, sw - 0.40, 0.42, title,
                    size=20.0, bold=True, color=C_CHARCOAL)
        add_rect(slide, sx + 0.20, sy + 1.18, sw - 0.40, 0.015, fill_color=C_RULE)
        add_textbox(slide, sx + 0.20, sy + 1.42, sw - 0.40, 0.40, line1,
                    size=15.0, bold=True, color=acc if acc != C_SLATE else C_CHARCOAL)
        add_textbox(slide, sx + 0.20, sy + 1.90, sw - 0.40, 0.60, line2,
                    size=13.5, color=C_SLATE)

        if idx < 3:
            add_textbox(slide, sx + sw, sy + 1.18, arrow_w, 0.45, "→",
                        size=22.0, bold=True, color=C_AMBER, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        sx += sw + arrow_w

    # Bottom control strip: what stays identical across every run
    add_rect(slide, 0.65, 5.02, 12.033, 1.14, fill_color=C_PANEL, border_color=C_RULE)
    add_textbox(slide, 0.90, 5.16, 11.5, 0.26, "HELD CONSTANT FOR FAIRNESS",
                size=10.5, bold=True, color=C_BLUE)

    controls = [
        ("Identical Seed & Split", C_BLUE_BG, C_BLUE),
        ("Response-Only Loss", C_TEAL_BG, C_TEAL),
        ("Greedy Decoding (n = 1,501)", C_AMBER_BG, C_AMBER_DK),
    ]
    pw = 3.68
    px = 0.90
    for ctxt, cbg, cacc in controls:
        add_accent_box(slide, px, 5.52, pw, 0.46, fill_color=cbg, accent_color=cacc)
        add_textbox(slide, px + 0.18, 5.52, pw - 0.24, 0.46, ctxt,
                    size=13.5, bold=True, color=cacc, anchor=MSO_ANCHOR.MIDDLE)
        px += pw + 0.25

    add_notes(slide,
        "Walk through the four-stage benchmark workflow: "
        "1) We start from untuned Qwen2.5-1.5B and 3B models treated strictly as frozen black-box backbones. "
        "2) Every run uses the exact same 80/10/10 Dolly-15k split. "
        "3) Five PEFT methods train for 3 epochs on isolated Git branches under the same budget. "
        "4) All checkpoints are evaluated with identical response-only loss masking and greedy decoding on all 1,501 test prompts.")


# =============================================================================
# SLIDE 4 — TEAM CONTRIBUTIONS
# =============================================================================
def build_slide_4(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 4,
        "Team Contributions",
        "Each member owned one PEFT method",
        "All five methods trained and evaluated on both 1.5B and 3B in separate Git branches.",
    )

    add_textbox(slide, 0.88, 1.50, 3.60, 0.28, "MEMBER", size=11.0, bold=True, color=C_BLUE)
    add_textbox(slide, 4.70, 1.50, 2.00, 0.28, "ROLL NO.", size=11.0, bold=True, color=C_BLUE)
    add_textbox(slide, 6.95, 1.50, 2.80, 0.28, "METHOD (1.5B & 3B)", size=11.0, bold=True, color=C_BLUE)
    add_textbox(slide, 10.10, 1.50, 2.55, 0.28, "GIT BRANCH", size=11.0, bold=True, color=C_BLUE, align=PP_ALIGN.RIGHT)

    rows = [
        ("Rizwan Abdullah", "BSAI23004", "QLoRA + Base", C_BLUE, C_BLUE_BG, "master"),
        ("Aurangzeb Imran Ayubi", "BSAI23021", "LoRA (FP16)", C_BLUE, C_BLUE_BG, "lora-feat"),
        ("Emmanuel Ilyas", "BSAI23032", "IA³ (4-bit)", C_TEAL, C_TEAL_BG, "feat/ia3"),
        ("Umer Siddiqui", "BSAI23038", "AdaLoRA (4-bit)", C_AMBER_DK, C_AMBER_BG, "adalora"),
        ("Syed Agha Ali Shah Kirmani", "BSAI23064", "Prompt Tuning", C_TEAL, C_TEAL_BG, "feat/prompt-tuning"),
    ]

    ry = 1.92
    rh = 0.80
    for idx, (name, roll, method, acc, pill_bg, branch) in enumerate(rows):
        row_bg = C_PANEL if idx % 2 == 0 else C_WHITE
        add_rect(slide, 0.65, ry, 12.033, rh, fill_color=row_bg)
        add_rect(slide, 0.65, ry, 0.065, rh, fill_color=acc)
        add_rect(slide, 0.65, ry + rh, 12.033, 0.01, fill_color=C_RULE)

        add_textbox(slide, 0.88, ry, 3.60, rh, name, size=15.5, bold=True, color=C_CHARCOAL, anchor=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, 4.70, ry, 2.00, rh, roll, size=14.0, color=C_SLATE, anchor=MSO_ANCHOR.MIDDLE)

        add_rect(slide, 6.95, ry + 0.18, 2.35, 0.44, fill_color=pill_bg)
        add_textbox(slide, 6.95, ry + 0.18, 2.35, 0.44, method,
                    size=13.5, bold=True, color=acc, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

        add_textbox(slide, 10.10, ry, 2.55, rh, branch,
                    size=13.2, bold=True, color=C_SLATE, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        ry += rh + 0.10

    add_notes(slide,
        "Introduce each teammate's ownership: Rizwan ran 4-bit QLoRA and untuned base baselines (master), "
        "Aurangzeb ran FP16 LoRA (lora-feat), Emmanuel ran IA³ (feat/ia3), Umer ran AdaLoRA and rank analysis (adalora), "
        "and Syed Agha ran Prompt Tuning (feat/prompt-tuning). Each method lives on its own branch.")


# =============================================================================
# SLIDE 5 — FIVE PEFT TECHNIQUES (ULTRA-BRIEF)
# =============================================================================
def build_slide_5(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 5,
        "Five PEFT Techniques",
        "How each method adapts a frozen LLM",
        "All five freeze Qwen2.5 · Adapter size spans 90× (14.1 MB down to 0.16 MB on 3B).",
    )

    cols = [
        (
            "Low-Rank Updates",
            C_BLUE_BG, C_BLUE,
            [
                ("LoRA (FP16)", "Rank-8 matrices · Mergeable", "0.12% · 14.1 MB"),
                ("QLoRA (4-bit)", "Rank-8 on 4-bit base weights", "0.12% · 14.1 MB"),
            ],
            "Highest capacity",
        ),
        (
            "Dynamic Pruning",
            C_AMBER_BG, C_AMBER_DK,
            [
                ("AdaLoRA (4-bit)", "SVD rank pruning (12 → 8)", "0.18% init · 12.2 MB"),
            ],
            "Adaptive rank budget",
        ),
        (
            "Ultra-Compact",
            C_TEAL_BG, C_TEAL,
            [
                ("IA³ (4-bit)", "Activation scaling vectors", "0.013% · 1.59 MB"),
                ("Prompt Tuning", "20 learned prefix tokens", "0.001% · 0.16 MB"),
            ],
            "Smallest & fastest",
        ),
    ]

    cw = 3.80
    gap = 0.315
    cx = 0.65

    for header, h_bg, acc, methods, foot in cols:
        add_accent_box(slide, cx, 1.54, cw, 0.86, fill_color=h_bg, accent_color=acc)
        add_textbox(slide, cx + 0.22, 1.54, cw - 0.32, 0.86, header,
                    size=17.5, bold=True, color=acc, anchor=MSO_ANCHOR.MIDDLE)

        add_textbox(slide, cx + cw / 2 - 0.20, 2.48, 0.40, 0.36, "↓",
                    size=18, bold=True, color=acc, align=PP_ALIGN.CENTER)

        my = 2.94
        for m_name, m_desc, m_stat in methods:
            mh = 1.28 if len(methods) == 2 else 1.55
            add_accent_box(slide, cx, my, cw, mh, fill_color=C_WHITE, accent_color=C_CHARCOAL, border_color=C_RULE)
            add_textbox(slide, cx + 0.22, my + 0.14, cw - 0.34, 0.34, m_name, size=16.5, bold=True, color=C_CHARCOAL)
            add_textbox(slide, cx + 0.22, my + 0.52, cw - 0.34, 0.34, m_desc, size=13.2, color=C_SLATE)
            add_textbox(slide, cx + 0.22, my + mh - 0.34, cw - 0.34, 0.26, m_stat, size=11.8, bold=True, color=acc)
            my += mh + 0.20

        add_rect(slide, cx, 5.88, cw, 0.015, fill_color=C_RULE)
        add_textbox(slide, cx, 5.98, cw, 0.34, foot, size=13.5, color=C_SLATE)
        cx += cw + gap

    add_notes(slide,
        "Explain each method briefly in plain words: "
        "LoRA adds small rank-8 matrices to attention projections in FP16 and merges cleanly at zero latency cost. "
        "QLoRA uses the same LoRA adapters on a 4-bit quantized base model to save memory. "
        "AdaLoRA starts at rank 12 and dynamically prunes less important singular values down to average rank 8. "
        "IA³ learns tiny vectors that multiply attention and FFN activations. "
        "Prompt Tuning only prepends 20 learned soft tokens to the input without touching internal layers.")


# =============================================================================
# SLIDE 6 — SHARED SETUP & METRICS
# =============================================================================
def build_slide_6(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 6,
        "Setup & Metrics",
        "Shared pipeline and six evaluation metrics",
        "Identical data split, 3-epoch budget, and greedy decoding across all five methods.",
    )

    add_rect(slide, 0.65, 1.52, 12.033, 1.24, fill_color=C_PANEL, border_color=C_RULE)

    add_textbox(slide, 0.90, 1.66, 4.2, 0.24, "DOLLY-15K SPLIT", size=10.5, bold=True, color=C_BLUE)
    pills = [("12,009 train", 0.90, 1.40), ("1,501 val", 2.58, 1.12), ("1,501 test", 3.98, 1.18)]
    for idx, (ptxt, px, pw) in enumerate(pills):
        add_rect(slide, px, 2.04, pw, 0.48, fill_color=C_BLUE_BG)
        add_textbox(slide, px, 2.04, pw, 0.48, ptxt, size=12.5, bold=True, color=C_BLUE,
                    align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if idx < 2:
            add_textbox(slide, px + pw + 0.02, 2.08, 0.24, 0.38, "→",
                        size=15, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

    add_rect(slide, 5.48, 1.72, 0.015, 0.84, fill_color=C_RULE)
    add_textbox(slide, 5.76, 1.66, 3.1, 0.24, "TRAINING", size=10.5, bold=True, color=C_TEAL)
    add_textbox(slide, 5.76, 2.00, 3.2, 0.58, "3 epochs · Batch 16\nSingle 15 GiB GPU",
                size=14.0, bold=True, color=C_CHARCOAL, line_spacing=1.22)

    add_rect(slide, 9.18, 1.72, 0.015, 0.84, fill_color=C_RULE)
    add_textbox(slide, 9.46, 1.66, 3.0, 0.24, "MODELS & EVAL", size=10.5, bold=True, color=C_AMBER_DK)
    add_textbox(slide, 9.46, 2.00, 3.0, 0.58, "Qwen2.5-1.5B & 3B\nGreedy decode (1,501)",
                size=14.0, bold=True, color=C_CHARCOAL, line_spacing=1.22)

    q_metrics = [
        ("BERTScore F1", "Semantic similarity"),
        ("ROUGE-1 / ROUGE-L", "Word overlap & format"),
        ("Perplexity", "Confidence (lower is better)"),
    ]
    e_metrics = [
        ("Adapter Size (MB)", "Pure weight storage"),
        ("Peak VRAM (GiB)", "Max GPU memory"),
        ("Train Time & Latency", "Training & reply speed"),
    ]

    add_textbox(slide, 0.65, 3.06, 5.8, 0.28, "QUALITY METRICS", size=11.5, bold=True, color=C_BLUE)
    my = 3.46
    for m_name, m_desc in q_metrics:
        add_accent_box(slide, 0.65, my, 5.80, 0.86, fill_color=C_BLUE_BG, accent_color=C_BLUE)
        add_textbox(slide, 0.90, my + 0.12, 5.35, 0.30, m_name, size=15.5, bold=True, color=C_BLUE)
        add_textbox(slide, 0.90, my + 0.46, 5.35, 0.28, m_desc, size=13.2, color=C_CHARCOAL)
        my += 1.00

    add_textbox(slide, 6.88, 3.06, 5.8, 0.28, "EFFICIENCY METRICS", size=11.5, bold=True, color=C_TEAL)
    my = 3.46
    for m_name, m_desc in e_metrics:
        add_accent_box(slide, 6.88, my, 5.80, 0.86, fill_color=C_TEAL_BG, accent_color=C_TEAL)
        add_textbox(slide, 7.13, my + 0.12, 5.35, 0.30, m_name, size=15.5, bold=True, color=C_TEAL)
        add_textbox(slide, 7.13, my + 0.46, 5.35, 0.28, m_desc, size=13.2, color=C_CHARCOAL)
        my += 1.00

    add_notes(slide,
        "Walk through the shared setup: Dolly-15k is split into 12,009 train, 1,501 validation, and 1,501 test examples. "
        "Every method trains for 3 epochs (2,253 steps) with response-only loss masking and greedy evaluation on all 1,501 prompts. "
        "We score three quality metrics (BERTScore F1, ROUGE, Perplexity) and three efficiency metrics (Adapter Size, VRAM, Speed).")


# =============================================================================
# SLIDE 7 — RESULTS: OUTPUT QUALITY (REPORT FIGURE 1)
# =============================================================================
def build_slide_7(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 7,
        "Results · Quality",
        "LoRA leads every quality metric at 1.5B and 3B",
        "Same exact order at both scales: LoRA > QLoRA > IA³ > Prompt Tuning > AdaLoRA > Base.",
    )

    # Report Figure 1: 3-panel quality scaling
    add_centered_picture(slide, PAPER_FIG_DIR / "fig1_quality_scaling.png", 0.50, 1.38, 12.33, 3.74, pad_x=0.04, pad_y=0.02)

    kpis = [
        ("0.892 F1 · 5.11 PPL", "LoRA (FP16) #1 on 3B", C_BLUE_BG, C_BLUE),
        ("−0.001 F1 gap", "QLoRA nearly matches LoRA", C_TEAL_BG, C_TEAL),
        ("53× fewer params", "3B Prompt Tuning > 1.5B LoRA", C_AMBER_BG, C_AMBER_DK),
    ]
    cw = 3.82
    cx = 0.65
    for big, sub, bg, acc in kpis:
        add_accent_box(slide, cx, 5.32, cw, 1.02, fill_color=bg, accent_color=acc)
        add_textbox(slide, cx + 0.20, 5.44, cw - 0.30, 0.38, big, size=18.5, bold=True, color=acc)
        add_textbox(slide, cx + 0.20, 5.88, cw - 0.30, 0.30, sub, size=13.2, bold=True, color=C_CHARCOAL)
        cx += cw + 0.285

    add_notes(slide,
        "Let the 3-panel report figure speak for itself. Three quick points to mention: "
        "1) LoRA wins BERTScore F1 (0.892), ROUGE-L (0.370), and Perplexity (5.11) on 3B. "
        "2) 4-bit QLoRA is almost tied with LoRA (only -0.001 F1 and +0.14 PPL gap). "
        "3) Scaling the base model from 1.5B to 3B matters more than adapter size — 3B Prompt Tuning beats 1.5B LoRA on perplexity with 53x fewer weights.")


# =============================================================================
# SLIDE 8 — RESULTS: EFFICIENCY (REPORT FIGURE 2 + COMPACT NUMBERS)
# =============================================================================
def build_slide_8(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 8,
        "Results · Efficiency",
        "Speed, memory, and storage trade-offs",
        "FP16 LoRA is 31% faster than QLoRA · Prompt Tuning is 90× smaller (0.16 MB) & fastest (3.91 s).",
    )

    # Report Figure 2: 2-panel Pareto frontiers
    add_centered_picture(slide, PAPER_FIG_DIR / "fig2_pareto_frontiers.png", 0.50, 1.24, 12.33, 3.48, pad_x=0.04, pad_y=0.02)

    headers = ["Method (3B)", "F1", "Size", "VRAM", "Train", "Latency"]
    rows = [
        ["LoRA (FP16)",     "0.892", "14.1 MB", "7.25 GiB", "5.22 h", "4.16 s"],
        ["QLoRA (4-bit)",   "0.891", "14.1 MB", "8.38 GiB", "6.83 h", "5.94 s"],
        ["IA³ (4-bit)",     "0.889", "1.59 MB", "8.35 GiB", "5.75 h", "4.78 s"],
        ["Prompt Tuning",   "0.886", "0.16 MB", "8.61 GiB", "5.17 h", "3.91 s"],
        ["AdaLoRA (4-bit)", "0.885", "12.2 MB", "8.38 GiB", "9.26 h", "6.36 s"],
    ]
    tbl_shape = slide.shapes.add_table(6, 6, Inches(0.65), Inches(4.80), Inches(12.033), Inches(1.62))
    tbl = tbl_shape.table
    col_w = [2.65, 1.55, 1.85, 1.95, 1.95, 2.083]
    aligns = [PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT]

    for i, cw in enumerate(col_w):
        tbl.columns[i].width = Inches(cw)

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_cell_borders(cell, top="0B5394", bottom="0B5394")
        p = cell.text_frame.paragraphs[0]
        p.alignment = aligns[c_idx]
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT
        r.font.size = Pt(11.0)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for r_idx, row_vals in enumerate(rows, start=1):
        bg = C_BLUE_BG if r_idx == 1 else (C_WHITE if r_idx % 2 == 0 else C_PANEL)
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            set_cell_borders(cell, bottom="D0DAE3")
            p = cell.text_frame.paragraphs[0]
            p.alignment = aligns[c_idx]
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(11.0)
            r.font.bold = (c_idx == 0 or r_idx == 1)
            r.font.color.rgb = C_BLUE if r_idx == 1 else (C_CHARCOAL if c_idx == 0 else C_SLATE)

    for r_idx in range(6):
        tbl.rows[r_idx].height = Inches(0.27)

    add_notes(slide,
        "Walk through the two Pareto plots from the report: LoRA, IA³, and Prompt Tuning form the optimal trade-off curve. "
        "Point out that 4-bit dequantization makes QLoRA 31% slower to train and serve than FP16 LoRA. "
        "IA³ cuts storage 9x to 1.59 MB, while Prompt Tuning cuts it 90x to 0.16 MB and achieves the lowest latency (3.91 s).")


# =============================================================================
# SLIDE 9 — KEY INSIGHTS (TASK SENSITIVITY + REPORT FIGURE 4 ADALORA RANKS)
# =============================================================================
def build_slide_9(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 9,
        "Key Insights",
        "Task sensitivity and AdaLoRA rank imbalance",
        "Structured tasks reward higher capacity · Uneven rank pruning hurt AdaLoRA.",
    )

    # Left: Dolly-15k task breakdown; Right: Report Figure 4 (AdaLoRA rank allocation)
    add_centered_picture(slide, FIG_DIR / "ac_fig3_categories.png", 0.62, 1.38, 5.88, 4.18, pad_x=0.04, pad_y=0.02)
    add_accent_box(slide, 0.65, 5.72, 5.82, 0.64, fill_color=C_BLUE_BG, accent_color=C_BLUE)
    add_textbox(slide, 0.88, 5.72, 5.45, 0.64,
                "Structured tasks (+0.27) drive gains · Open tasks favor IA³",
                size=12.8, bold=True, color=C_CHARCOAL, anchor=MSO_ANCHOR.MIDDLE)

    add_rect(slide, 6.66, 1.48, 0.015, 4.88, fill_color=C_RULE)

    add_centered_picture(slide, PAPER_FIG_DIR / "fig4_adalora_ranks.png", 6.84, 1.38, 5.88, 4.18, pad_x=0.04, pad_y=0.02)
    add_accent_box(slide, 6.86, 5.72, 5.82, 0.64, fill_color=C_AMBER_BG, accent_color=C_AMBER_DK)
    add_textbox(slide, 7.09, 5.72, 5.45, 0.64,
                "k/v maxed (~12), q/o starved (3.5–4.5) · Slowest (9.3 h)",
                size=12.8, bold=True, color=C_CHARCOAL, anchor=MSO_ANCHOR.MIDDLE)

    add_notes(slide,
        "Explain the two charts conversationally: "
        "On the left, almost all accuracy gains come from structured tasks like Classification (+0.27), Extraction, and Closed QA, "
        "whereas on open-ended tasks like Open QA and Brainstorming, tiny IA³ matches QLoRA. "
        "On the right (from our report), AdaLoRA's global pruning maxed out k_proj and v_proj at rank 12 while starving q_proj and o_proj down to 3.5–4.5, "
        "causing the lowest accuracy despite taking the longest to train (9.3 h) and serve (6.4 s).")


# =============================================================================
# SLIDE 10 — WHICH METHOD TO USE (MINIMAL VISUAL GUIDE)
# =============================================================================
def build_slide_10(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_chrome(
        slide, 10,
        "Decision Guide",
        "Which PEFT method should you choose?",
        "Scale the base model first — then pick LoRA, IA³, or Prompt Tuning for your budget.",
    )

    add_textbox(slide, 0.88, 1.50, 4.20, 0.28, "PRIORITY", size=11.0, bold=True, color=C_BLUE)
    add_textbox(slide, 5.40, 1.50, 2.50, 0.28, "RECOMMENDED", size=11.0, bold=True, color=C_BLUE)
    add_textbox(slide, 8.30, 1.50, 4.35, 0.28, "3B HIGHLIGHT", size=11.0, bold=True, color=C_BLUE, align=PP_ALIGN.RIGHT)

    recs = [
        ("Best quality & fast merging",    "LoRA (FP16)",   C_BLUE, C_BLUE_BG,  "0.892 F1 · 5.11 PPL · 4.16 s"),
        ("Strict 4-bit GPU memory",        "QLoRA (4-bit)", C_BLUE, C_SLATE_BG, "0.891 F1 · 99.8% of LoRA"),
        ("Best quality-per-MB balance",    "IA³ (4-bit)",   C_TEAL, C_TEAL_BG,  "1.59 MB (9× smaller) · 4.78 s"),
        ("Many adapters & lowest latency", "Prompt Tuning", C_TEAL, C_TEAL_BG,  "0.16 MB (90× smaller) · 3.91 s"),
    ]

    ry = 1.92
    rh = 0.90
    for idx, (priority, method, acc, badge_bg, stat) in enumerate(recs):
        row_bg = C_BLUE_BG if idx == 0 else (C_PANEL if idx % 2 == 0 else C_WHITE)
        add_rect(slide, 0.65, ry, 12.033, rh, fill_color=row_bg)
        add_rect(slide, 0.65, ry, 0.065, rh, fill_color=acc)
        add_rect(slide, 0.65, ry + rh, 12.033, 0.01, fill_color=C_RULE)

        add_textbox(slide, 0.88, ry, 4.30, rh, priority,
                    size=16.5, bold=True, color=C_CHARCOAL, anchor=MSO_ANCHOR.MIDDLE)

        add_rect(slide, 5.40, ry + 0.21, 2.35, 0.48, fill_color=C_WHITE if idx == 0 else badge_bg,
                 border_color=acc if idx == 0 else None, border_pt=1.0)
        add_textbox(slide, 5.40, ry + 0.21, 2.35, 0.48, method,
                    size=14.2, bold=True, color=acc, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

        add_textbox(slide, 8.15, ry, 4.45, rh, stat,
                    size=14.2, bold=True, color=acc if idx == 0 else C_SLATE,
                    align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        ry += rh + 0.12

    add_textbox(slide, 0.65, 6.08, 12.033, 0.30,
                "Avoid default AdaLoRA without rank floors · Stop LoRA/QLoRA at Epoch 2 to save ~33% training time.",
                size=12.0, color=C_SLATE)

    add_notes(slide,
        "Wrap up clearly: there is no single winner for every case. "
        "Use FP16 LoRA for top quality and zero-overhead merged serving; QLoRA when 4-bit memory is mandatory; "
        "IA³ when you want small 1.6 MB adapters with strong accuracy; and Prompt Tuning for massive multi-tenant hosting and lowest latency. "
        "Avoid default AdaLoRA unless per-projection rank floors are added.")


def main():
    prs = new_prs()
    build_slide_1(prs)
    build_slide_2(prs)
    build_slide_3(prs)
    build_slide_4(prs)
    build_slide_5(prs)
    build_slide_6(prs)
    build_slide_7(prs)
    build_slide_8(prs)
    build_slide_9(prs)
    build_slide_10(prs)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"[OK] Saved ultra-clean minimal-text 10-slide deck to {OUT_PPTX}")


if __name__ == "__main__":
    main()
