"""Generate a 3-slide deck explaining MAE v2 pretraining + exp4a (Track 1).

Slides:
  1. MAE v2 Stage-1 self-supervised pretraining (architecture + recipe).
  2. exp4a Stage-2 architecture (ViT-B + divided space-time + Perceiver head).
  3. exp4a training recipe + result.

Run:  .venv/bin/python scripts/make_mae_exp4a_slides.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR

# ---- palette --------------------------------------------------------------
INK    = RGBColor(0x1A, 0x1A, 0x2E)   # near-black title ink
BLUE   = RGBColor(0x2D, 0x6C, 0xDF)   # encoder / primary
TEAL   = RGBColor(0x16, 0xA0, 0x85)   # decoder / secondary
AMBER  = RGBColor(0xE8, 0x8B, 0x1A)   # masking / highlight
PURPLE = RGBColor(0x7C, 0x4D, 0xCB)   # perceiver / head
GREY   = RGBColor(0x6B, 0x72, 0x80)   # muted text
LIGHT  = RGBColor(0xF1, 0xF4, 0xF9)   # panel fill
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
RED    = RGBColor(0xC0, 0x39, 0x39)
GREEN  = RGBColor(0x2E, 0x8B, 0x4E)

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide():
    return prs.slides.add_slide(BLANK)


def box(s, x, y, w, h, fill=WHITE, line=BLUE, line_w=1.5, rounded=True):
    shp = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line; shp.line.width = Pt(line_w)
    shp.shadow.inherit = False
    return shp


def txt(shp, lines, size=12, color=INK, bold=False, align=PP_ALIGN.CENTER,
        anchor=MSO_ANCHOR.MIDDLE, font="Calibri"):
    tf = shp.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.06); tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03); tf.margin_bottom = Inches(0.03)
    if isinstance(lines, str):
        lines = [(lines, {})]
    for i, item in enumerate(lines):
        if isinstance(item, tuple):
            text, opt = item
        else:
            text, opt = item, {}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opt.get("align", align)
        r = p.add_run(); r.text = text
        f = r.font
        f.size = Pt(opt.get("size", size)); f.bold = opt.get("bold", bold)
        f.color.rgb = opt.get("color", color); f.name = opt.get("font", font)
    return shp


def textbox(s, x, y, w, h, lines, **kw):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    txt(tb, lines, anchor=kw.pop("anchor", MSO_ANCHOR.TOP), **kw)
    return tb


def arrow(s, x1, y1, x2, y2, color=GREY, w=2.0):
    cn = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    cn.line.color.rgb = color; cn.line.width = Pt(w)
    from pptx.oxml.ns import qn
    le = cn.line._get_or_add_ln()
    tail = le.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'})
    le.append(tail)
    return cn


def title(s, text, sub=None):
    box(s, 0, 0, 13.333, 0.95, fill=INK, line=None, rounded=False)
    tb = s.shapes.add_textbox(Inches(0.45), Inches(0.08), Inches(12.4), Inches(0.8))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; r = p.add_run(); r.text = text
    r.font.size = Pt(26); r.font.bold = True; r.font.color.rgb = WHITE
    if sub:
        p2 = tf.add_paragraph(); r2 = p2.add_run(); r2.text = sub
        r2.font.size = Pt(13); r2.font.color.rgb = RGBColor(0xB9, 0xC4, 0xDA)


def bullets(s, x, y, w, h, items, size=12.5, gap=True, header=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    first = True
    if header:
        p = tf.paragraphs[0]; first = False
        r = p.add_run(); r.text = header
        r.font.size = Pt(13.5); r.font.bold = True; r.font.color.rgb = BLUE
    for it in items:
        text, opt = (it if isinstance(it, tuple) else (it, {}))
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(5 if gap else 1)
        lvl = opt.get("lvl", 0)
        bullet = "▸ " if lvl == 0 else "   • "
        r = p.add_run(); r.text = bullet + text
        r.font.size = Pt(opt.get("size", size))
        r.font.color.rgb = opt.get("color", INK if lvl == 0 else GREY)
        r.font.bold = opt.get("bold", False)
    return tb


# ===========================================================================
# SLIDE 1 — MAE v2 Stage-1 pretraining
# ===========================================================================
s = slide()
title(s, "MAE v2 — Stage-1 self-supervised pretraining",
      "He et al. 2022 image-MAE, scaled to ViT-B/16 + VideoMAE-v2 dual masking · trained from scratch on challenge frames (Track 1)")

# left: diagram
dy = 1.5
# input frame w/ masked patches
box(s, 0.5, dy+0.7, 1.5, 1.8, fill=LIGHT, line=GREY, line_w=1.2)
txt(_ := s.shapes[-1], [("input frame", {"size":11,"bold":True}),
                         ("14×14 = 196", {"size":9.5,"color":GREY}),
                         ("patches", {"size":9.5,"color":GREY})])
# mask block
box(s, 2.35, dy+0.95, 1.25, 1.3, fill=RGBColor(0xFD,0xF1,0xDD), line=AMBER, line_w=1.6)
txt(s.shapes[-1], [("mask 75%", {"size":11,"bold":True,"color":AMBER}),
                    ("random", {"size":9.5,"color":GREY}),
                    ("spatial", {"size":9.5,"color":GREY})])
# encoder
box(s, 4.0, dy+0.55, 1.95, 2.1, fill=RGBColor(0xE3,0xEC,0xFB), line=BLUE, line_w=2)
txt(s.shapes[-1], [("ViT-B encoder", {"size":13,"bold":True,"color":BLUE}),
                    ("768 / 12 / 12", {"size":10.5,"color":INK}),
                    ("~86 M params", {"size":10,"color":GREY}),
                    ("", {"size":4}),
                    ("sees ONLY the", {"size":10,"color":GREY}),
                    ("25% visible patches", {"size":10.5,"bold":True,"color":INK})])
# decoder
box(s, 6.35, dy+0.7, 1.9, 1.8, fill=RGBColor(0xDC,0xF2,0xEC), line=TEAL, line_w=2)
txt(s.shapes[-1], [("ViT decoder", {"size":12.5,"bold":True,"color":TEAL}),
                    ("512 / 8", {"size":10.5,"color":INK}),
                    ("(discarded after", {"size":9.5,"color":GREY}),
                    ("pretraining)", {"size":9.5,"color":GREY}),
                    ("", {"size":3}),
                    ("visible + 50% subset", {"size":9.5,"color":INK}),
                    ("of masked tokens", {"size":9.5,"color":INK})])
# loss target
box(s, 8.65, dy+0.95, 1.35, 1.3, fill=WHITE, line=RED, line_w=1.6)
txt(s.shapes[-1], [("MSE", {"size":13,"bold":True,"color":RED}),
                    ("norm-pix", {"size":10,"color":INK}),
                    ("on masked", {"size":9.5,"color":GREY}),
                    ("patches only", {"size":9.5,"color":GREY})])

arrow(s, 2.0, dy+1.6, 2.35, dy+1.6)
arrow(s, 3.6, dy+1.6, 4.0, dy+1.6)
arrow(s, 5.95, dy+1.6, 6.35, dy+1.6)
arrow(s, 8.25, dy+1.6, 8.65, dy+1.6)

# dual-mask caption
textbox(s, 4.0, dy+2.75, 4.25, 0.5,
        [("↑ asymmetric: heavy encoder on few tokens, light decoder — dual masking (VideoMAE-v2 §3.2)",
          {"size":10,"color":PURPLE,"align":PP_ALIGN.LEFT})])

# right: recipe panel
box(s, 10.25, dy+0.45, 2.85, 2.45, fill=LIGHT, line=None)
bullets(s, 10.4, dy+0.55, 2.6, 2.3,
        [("mask ratio 0.75 random", {"size":10.5}),
         ("dec_keep_ratio 0.50", {"size":10.5}),
         ("800 epochs, 40 warmup", {"size":10.5}),
         ("AdamW(.9,.95), wd 0.05, cosine", {"size":10.5}),
         ("bf16 + grad-clip 1.0 + grad-ckpt", {"size":10.5}),
         ("drop_path 0→0.1 linear", {"size":10.5}),
         ("RRC scale 0.2–1.0", {"size":10.5}),
         ("NO hflip, NO ColorJitter", {"size":10.5,"color":RED,"bold":True})],
        header="Recipe")

# bottom strip — why it matters
box(s, 0.5, 6.35, 12.33, 0.85, fill=INK, line=None)
textbox(s, 0.7, 6.45, 12.0, 0.7,
        [("Output: a from-scratch ViT-B/16 backbone (ckpt mae_stage1_v2.pt). No ImageNet, no external weights. "
          "No hflip/ColorJitter because SSv2 labels are direction- and appearance-sensitive — flipping silently mislabels motion.",
          {"size":11.5,"color":WHITE,"align":PP_ALIGN.LEFT})],
        anchor=MSO_ANCHOR.MIDDLE)

# ===========================================================================
# SLIDE 2 — exp4a Stage-2 architecture
# ===========================================================================
s = slide()
title(s, "exp4a — Stage-2 architecture",
      "MAE v2 ViT-B/16 backbone → divided space-time (last K=6 blocks) → full-token Perceiver head · num_frames = 4 (hard cap)")

cx = 1.0
# input
box(s, cx, 1.45, 2.0, 0.9, fill=LIGHT, line=GREY, line_w=1.2)
txt(s.shapes[-1], [("input clip", {"size":12,"bold":True}),
                    ("(B, 4, 3, 224, 224)", {"size":10,"color":GREY})])
arrow(s, cx+1.0, 2.35, cx+1.0, 2.7)

# patch embed
box(s, cx-0.1, 2.7, 2.2, 0.75, fill=WHITE, line=BLUE, line_w=1.4)
txt(s.shapes[-1], [("per-frame patch-embed", {"size":10.5,"bold":True,"color":BLUE}),
                    ("+ sincos pos + CLS", {"size":9.5,"color":GREY})])
arrow(s, cx+1.0, 3.45, cx+1.0, 3.8)

# blocks 0-5
box(s, cx-0.1, 3.8, 2.2, 0.95, fill=RGBColor(0xE3,0xEC,0xFB), line=BLUE, line_w=1.8)
txt(s.shapes[-1], [("ViT-B blocks 0–5", {"size":11.5,"bold":True,"color":BLUE}),
                    ("spatial attention only", {"size":10,"color":INK})])
arrow(s, cx+1.0, 4.75, cx+1.0, 5.1)

# blocks 6-11 spacetime
box(s, cx-0.25, 5.1, 2.5, 1.25, fill=RGBColor(0xDE,0xD3,0xF3), line=PURPLE, line_w=2)
txt(s.shapes[-1], [("ViT-B blocks 6–11", {"size":11.5,"bold":True,"color":PURPLE}),
                    ("SpaceTimeBlock (K=6)", {"size":10.5,"bold":True,"color":INK}),
                    ("temporal-attn over T", {"size":9.5,"color":GREY}),
                    ("→ spatial attn + MLP", {"size":9.5,"color":GREY}),
                    ("zero-init temporal proj", {"size":9,"color":PURPLE})])

# arrow to right column
arrow(s, cx+2.25, 5.7, 5.4, 5.7)

# all tokens
box(s, 5.4, 5.2, 2.5, 1.0, fill=WHITE, line=GREY, line_w=1.4)
txt(s.shapes[-1], [("return_all_tokens", {"size":11,"bold":True}),
                    ("(B, 4, 197, 768)", {"size":10,"color":GREY})])
arrow(s, 6.65, 5.2, 6.65, 4.55)

# perceiver
box(s, 5.2, 2.85, 2.9, 1.7, fill=RGBColor(0xEC,0xE3,0xF8), line=PURPLE, line_w=2)
txt(s.shapes[-1], [("Perceiver head", {"size":13,"bold":True,"color":PURPLE}),
                    ("16 learned queries", {"size":10.5,"color":INK}),
                    ("cross-attn → 4× self-attn", {"size":10,"color":INK}),
                    ("temporal pos = sinusoidal", {"size":9.5,"color":GREY}),
                    ("+ scale", {"size":9.5,"color":GREY}),
                    ("mean over queries → (B,768)", {"size":10,"bold":True,"color":INK})])
arrow(s, 6.65, 2.85, 6.65, 2.5)

# linear head
box(s, 5.4, 1.7, 2.5, 0.8, fill=WHITE, line=GREEN, line_w=1.8)
txt(s.shapes[-1], [("Linear → 33 classes", {"size":12,"bold":True,"color":GREEN})])

# aux head
box(s, 8.35, 2.95, 2.4, 1.5, fill=RGBColor(0xFB,0xEC,0xE9), line=RED, line_w=1.6)
txt(s.shapes[-1], [("pair-direction aux", {"size":11.5,"bold":True,"color":RED}),
                    ("(weight 0.3)", {"size":10,"color":INK}),
                    ("", {"size":3}),
                    ("6 ordered frame pairs", {"size":9.5,"color":GREY}),
                    ("targets time-reversal &", {"size":9.5,"color":GREY}),
                    ("pretend-vs-real errors", {"size":9.5,"color":GREY})])
arrow(s, 8.1, 3.7, 8.35, 3.7, color=RED)

# right info panel
box(s, 11.0, 1.45, 2.1, 3.2, fill=LIGHT, line=None)
bullets(s, 11.12, 1.55, 1.9, 3.0,
        [("ViT-B/16 768/12/12", {"size":10}),
         ("from MAE v2 Stage-1", {"size":10,"color":GREY,"lvl":1}),
         ("temporal heads = 12", {"size":10}),
         ("EMA 0.9999", {"size":10}),
         ("SWA(EMA) from ep 40", {"size":10}),
         ("inputs [0.5,0.5,0.5]", {"size":10}),
         ("matches Stage-1 norm", {"size":9.5,"color":GREY,"lvl":1})],
        header="Key dims")

# legend / note
box(s, 1.0, 6.55, 9.6, 0.7, fill=INK, line=None)
textbox(s, 1.2, 6.62, 9.2, 0.6,
        [("Divided space-time (TimeSformer-style) only in the top half of the backbone; the Perceiver compresses all 4×197 tokens "
          "into 16 queries — temporal reasoning lives in both stages.",
          {"size":11,"color":WHITE,"align":PP_ALIGN.LEFT})], anchor=MSO_ANCHOR.MIDDLE)

# ===========================================================================
# SLIDE 3 — exp4a recipe + result
# ===========================================================================
s = slide()
title(s, "exp4a — training recipe & result",
      "Proven exp3a core ported onto the bigger MAE v2 backbone; every off-limits / wash lever stripped")

# left: recipe table-ish
box(s, 0.5, 1.4, 4.0, 5.2, fill=LIGHT, line=None)
bullets(s, 0.7, 1.55, 3.7, 5.0,
        [("optimizer  AdamW", {"size":11.5}),
         ("lr 1.5e-4 · LLRD 0.65", {"size":11.5}),
         ("60 epochs · 8 warmup", {"size":11.5}),
         ("batch size 8 · AMP", {"size":11.5}),
         ("weight decay 0.05", {"size":11.5}),
         ("label smoothing 0.15", {"size":11.5}),
         ("drop_path 0→0.30 linear", {"size":11.5}),
         ("dropout 0.30 (head)", {"size":11.5}),
         ("grad-clip 0.5", {"size":11.5}),
         ("EMA 0.9999", {"size":11.5}),
         ("SWA over EMA from ep 40", {"size":11.5}),
         ("pair-direction aux w=0.3", {"size":11.5}),
         ("strong clip aug · no hflip", {"size":11.5,"color":RED,"bold":True})],
        header="Recipe (hyperparameters)", size=11.5)

# middle: kept vs removed
box(s, 4.8, 1.4, 4.0, 5.2, fill=WHITE, line=GREEN, line_w=1.5)
bullets(s, 4.95, 1.55, 3.75, 2.4,
        [("ViT-B/16 MAE v2 backbone", {"size":11}),
         ("(was ViT-S/16 MAE v1)", {"size":9.5,"color":GREY,"lvl":1}),
         ("K=6 divided space-time", {"size":11}),
         ("4-layer Perceiver head", {"size":11}),
         ("pair-direction aux (w=0.3)", {"size":11}),
         ("SWA tail averaging (NEW)", {"size":11})],
        header="✓ KEPT / ADDED", size=11)
box(s, 4.8, 4.25, 4.0, 2.35, fill=WHITE, line=RED, line_w=1.5)
bullets(s, 4.95, 4.4, 3.75, 2.1,
        [("distillation / teacher", {"size":11}),
         ("(born-again was off-limits)", {"size":9.5,"color":GREY,"lvl":1}),
         ("multi-clip consistency KL", {"size":11}),
         ("(measured wash)", {"size":9.5,"color":GREY,"lvl":1}),
         ("mixup / cutmix", {"size":11}),
         ("(bad SSv2 label semantics)", {"size":9.5,"color":GREY,"lvl":1})],
        header="✗ REMOVED vs exp3a", size=11)

# right: result
box(s, 9.1, 1.4, 3.7, 2.55, fill=RGBColor(0xE6,0xF4,0xEA), line=GREEN, line_w=2)
txt(s.shapes[-1], [("Best real-val top-1", {"size":13,"color":INK}),
                    ("0.4971", {"size":40,"bold":True,"color":GREEN}),
                    ("@ epoch 15", {"size":12,"color":GREY}),
                    ("", {"size":4}),
                    ("vs exp3a 0.4938  (+0.33 pp)", {"size":11.5,"color":INK}),
                    ("new Jabiru high", {"size":10.5,"color":GREY})])

box(s, 9.1, 4.15, 3.7, 2.45, fill=LIGHT, line=None)
bullets(s, 9.25, 4.28, 3.45, 2.2,
        [("overfit hard after ep ~15", {"size":11}),
         ("interrupted @ ep 32", {"size":11}),
         ("→ motivated exp4b", {"size":10.5,"color":GREY,"lvl":1}),
         ("    anti-overfit recipe", {"size":10.5,"color":GREY,"lvl":1}),
         ("submission:", {"size":11,"bold":True}),
         ("exp4a_best_ep15_val0497.csv", {"size":10,"color":BLUE})],
        header="Takeaways", size=11)

prs.save("/Data/challenge_sb/mae_exp4a_presentation.pptx")
print("saved /Data/challenge_sb/mae_exp4a_presentation.pptx ;", len(prs.slides._sldIdLst), "slides")
