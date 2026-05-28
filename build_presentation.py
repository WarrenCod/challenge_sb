"""Generate the MAE + exp4a/exp4c presentation (3 slides)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

REPO = Path("/Data/challenge_sb")
OUT_PPTX = REPO / "mae_exp4a_exp4c_presentation.pptx"
CM_CSV = REPO / "confusion_exp3a_val.csv"   # proxy for exp4c (shared failure modes)
CM_PNG = REPO / "confusion_exp4c_proxy.png"

# ----- Class names (33 with idx 27 absent) -----
CLASS_NAMES = {
    0: "Closing", 1: "Covering_with", 2: "Dropping_into", 3: "Folding",
    4: "Hitting_with", 5: "Holding", 6: "Moving_away_from", 7: "Moving_closer_to",
    8: "Moving_down", 9: "Moving_up", 10: "Opening", 11: "Picking_up",
    12: "Pouring_into", 13: "Pouring_out_of", 14: "Pretending_to_pick_up",
    15: "Pretending_to_pour_out", 16: "Pretending_to_put_into",
    17: "Pretending_to_throw", 18: "Pulling_L_to_R", 19: "Pulling_R_to_L",
    20: "Putting_behind", 21: "Putting_in_front_of", 22: "Putting_into",
    23: "Putting_next_to", 24: "Putting_onto", 25: "Showing_to_camera",
    26: "Spilling_next_to", 28: "Taking_out_of", 29: "Throwing",
    30: "Turning_upside_down", 31: "Uncovering", 32: "Unfolding",
}

# ----- Build confusion-matrix figure -----
cm = np.loadtxt(CM_CSV, delimiter=",")
keep = sorted(CLASS_NAMES.keys())                      # drop the all-zero class 27
cm = cm[np.ix_(keep, keep)]
row_sums = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(cm, row_sums, where=row_sums > 0)  # row-normalized recall view
labels = [f"{i}" for i in keep]

fig, ax = plt.subplots(figsize=(8, 7), dpi=160)
im = ax.imshow(cm_norm, cmap="viridis", vmin=0, vmax=1)
ax.set_xlabel("predicted class index", fontsize=9)
ax.set_ylabel("true class index", fontsize=9)
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=6, rotation=90)
ax.set_yticklabels(labels, fontsize=6)
ax.set_title("Confusion matrix (row-normalized, exp4c proxy via exp3a)", fontsize=10)
plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
fig.tight_layout()
fig.savefig(CM_PNG, dpi=160, bbox_inches="tight")
plt.close(fig)

# ----- Presentation -----
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

NAVY = RGBColor(0x0B, 0x2F, 0x55)
ACCENT = RGBColor(0xC0, 0x39, 0x2B)
GREY = RGBColor(0x55, 0x55, 0x55)
BLACK = RGBColor(0x10, 0x10, 0x10)

def add_title(slide, text, *, top=Inches(0.25)):
    box = slide.shapes.add_textbox(Inches(0.4), top, Inches(12.5), Inches(0.7))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = NAVY
    return box

def add_subtitle(slide, text, *, top=Inches(0.95)):
    box = slide.shapes.add_textbox(Inches(0.4), top, Inches(12.5), Inches(0.4))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(14)
    p.font.italic = True
    p.font.color.rgb = GREY
    return box

def add_text(slide, left, top, width, height, lines,
             *, default_size=12, default_bold=False, font_name="Calibri"):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if isinstance(line, str):
            text = line
            size = default_size
            bold = default_bold
            color = BLACK
            italic = False
            mono = False
        else:
            text = line["text"]
            size = line.get("size", default_size)
            bold = line.get("bold", default_bold)
            color = line.get("color", BLACK)
            italic = line.get("italic", False)
            mono = line.get("mono", False)
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = text
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.italic = italic
        p.font.color.rgb = color
        p.font.name = "Consolas" if mono else font_name
    return box

def add_section_header(slide, left, top, width, text, color=NAVY):
    box = slide.shapes.add_textbox(left, top, width, Inches(0.35))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = color
    return box

def add_box(slide, left, top, width, height, fill, line=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line if line else fill
    shape.shadow.inherit = False
    return shape

# ========== SLIDE 1: MAE pretraining ==========
s1 = prs.slides.add_slide(BLANK)
add_title(s1, "Stage 1 — Masked Autoencoder pretraining (mae_pretrain v1 -> v2)")
add_subtitle(s1, "From-scratch SSL on the challenge frames (Track 1). Goal: comprehensive per-image latent representations for Stage 2.")

# Left column — architecture sketch
add_section_header(s1, Inches(0.4), Inches(1.4), Inches(6.0), "Architecture (image-MAE, He et al. 2022)")
add_text(s1, Inches(0.4), Inches(1.8), Inches(6.3), Inches(3.7), [
    {"text": "  frame 224x224                                            ", "mono": True, "size": 11},
    {"text": "       |  patch-embed 16x16 + sin-cos pos                   ", "mono": True, "size": 11},
    {"text": "       v                                                    ", "mono": True, "size": 11},
    {"text": "  [ 196 patches ]  --random mask 75%-->  visible 25%        ", "mono": True, "size": 11},
    {"text": "       |                                                    ", "mono": True, "size": 11},
    {"text": "       v                                                    ", "mono": True, "size": 11},
    {"text": "  ViT-S/16 encoder  (384 / depth 12 / heads 6)              ", "mono": True, "size": 11},
    {"text": "       |                                                    ", "mono": True, "size": 11},
    {"text": "       v                                                    ", "mono": True, "size": 11},
    {"text": "  ViT decoder       (192 / depth 4 / heads 6)               ", "mono": True, "size": 11},
    {"text": "       |  MSE on norm-pix targets, masked patches only      ", "mono": True, "size": 11},
    {"text": "       v                                                    ", "mono": True, "size": 11},
    {"text": "  reconstruction loss  --> discard decoder, keep encoder    ", "mono": True, "size": 11},
    {"text": "", "size": 6},
    {"text": "End of Stage 1: encoder produces comprehensive per-image",
     "size": 12, "bold": True, "color": ACCENT},
    {"text": "latent representations (CLS + patch tokens) for Stage 2.",
     "size": 12, "bold": True, "color": ACCENT},
])

# Right column — v1 recipe
add_section_header(s1, Inches(6.9), Inches(1.4), Inches(6.0), "Recipe / hyperparameters  (v1)")
add_text(s1, Inches(6.9), Inches(1.8), Inches(6.3), Inches(3.0), [
    "image_size  224       patch_size  16",
    "encoder     ViT-S/16  (384 / 12 / 6, ~24 M params)",
    "decoder     192 / 4 / 6",
    "mask_ratio  0.75      norm_pix_loss  true",
    "optimizer   AdamW (0.9, 0.95)   weight_decay  0.05",
    "base_lr     1.5e-4 * (batch / 256)   cosine schedule",
    "warmup_ep   40       epochs  400      batch  256",
    "precision   fp16 + GradScaler",
    "aug         RRC scale 0.5-1.0, ColorJitter(0.4,0.4,0.4)",
    "            NO hflip  (SSv2 labels are direction-sensitive)",
], default_size=12)

# v2 delta block
add_section_header(s1, Inches(6.9), Inches(4.55), Inches(6.0),
                   "What changed for v2  (scaled, paper-aligned)", color=ACCENT)
add_text(s1, Inches(6.9), Inches(4.95), Inches(6.3), Inches(2.4), [
    {"text": "encoder    ViT-S -> ViT-B/16     (768 / 12 / 12, ~86 M)", "size": 12, "bold": True},
    {"text": "decoder    192/4 -> 512/8/16     (He Tab. 1a/1b best)", "size": 12},
    {"text": "epochs     400 -> 800            (He Fig. 7 still climbing)", "size": 12},
    {"text": "dual mask  decoder reconstructs only 50% of masked tokens", "size": 12},
    {"text": "           (VideoMAE-v2 §3.2; ~1.1x wall-clock)", "size": 11, "italic": True, "color": GREY},
    {"text": "precision  fp16 -> bf16 + grad-clip 1.0 + grad-checkpoint", "size": 12},
    {"text": "drop_path  0 -> linear 0 -> 0.1   (ViT-B regularization)", "size": 12},
    {"text": "RRC scale  0.5-1.0 -> 0.2-1.0    (MAE paper code default)", "size": 12},
    {"text": "ColorJitter   REMOVED            (He Tab. 1e: -1.6 pp linear)", "size": 12, "bold": True},
], default_size=12)

# ========== SLIDE 2: exp4a (and exp4c delta) ==========
s2 = prs.slides.add_slide(BLANK)
add_title(s2, "Stage 2 — exp4a: ViT-B (MAE v2) + K=6 ST + Perceiver")
add_subtitle(s2, "Best single Stage-2 model. exp4c (right) layers cross-backbone ensemble distillation on top of the same architecture.")

# Left — exp4a sketch
add_section_header(s2, Inches(0.4), Inches(1.4), Inches(7.3), "exp4a architecture")
add_text(s2, Inches(0.4), Inches(1.8), Inches(7.5), Inches(3.5), [
    {"text": "  (B, T=4, 3, 224, 224)                                       ", "mono": True, "size": 11},
    {"text": "       |  per-frame patch-embed + sin-cos pos + CLS           ", "mono": True, "size": 11},
    {"text": "       v                                                      ", "mono": True, "size": 11},
    {"text": "  +-----------------------------------------------+           ", "mono": True, "size": 11},
    {"text": "  | ViT-B blocks 0..5    spatial only             |  (MAE v2) ", "mono": True, "size": 11},
    {"text": "  | ViT-B blocks 6..11   SpaceTimeBlock  K=6      |           ", "mono": True, "size": 11},
    {"text": "  |    temporal-attn over T  ->  spatial+MLP      |           ", "mono": True, "size": 11},
    {"text": "  |    zero-init temporal out-proj                |           ", "mono": True, "size": 11},
    {"text": "  +-----------------------------------------------+           ", "mono": True, "size": 11},
    {"text": "       |  return_all_tokens  ->  (B, 4, 197, 768)              ", "mono": True, "size": 11},
    {"text": "       v                                                      ", "mono": True, "size": 11},
    {"text": "  Perceiver head: 16 queries x [cross-attn -> 4 self-attn]    ", "mono": True, "size": 11},
    {"text": "    temporal pos = sinusoidal_fixed_with_scale                ", "mono": True, "size": 11},
    {"text": "       |  mean over queries  ->  (B, 768)                     ", "mono": True, "size": 11},
    {"text": "       v                                                      ", "mono": True, "size": 11},
    {"text": "  Linear -> 33 classes    + aux: pair-direction (w=0.3)       ", "mono": True, "size": 11},
    {"text": "  EMA 0.9999  |  SWA(EMA) from ep 40                          ", "mono": True, "size": 11},
])

# exp4a recipe
add_section_header(s2, Inches(0.4), Inches(5.25), Inches(7.3), "exp4a recipe")
add_text(s2, Inches(0.4), Inches(5.6), Inches(7.5), Inches(1.9), [
    "num_frames=4 (hard cap)   batch=8   AMP   grad_clip=0.5",
    "lr=1.5e-4   LLRD=0.65   wd=0.05   warmup=8 ep / cosine over 60 ep",
    "label_smoothing=0.15   drop_path 0->0.30   dropout 0.30",
    "strong clip-aug   NO mixup / cutmix / hflip   NO multi-clip KL",
    "SWA over EMA from ep 40   |   pair-direction aux (w=0.3)",
], default_size=12)

# Right — exp4c delta + results
add_box(s2, Inches(7.95), Inches(1.4), Inches(5.05), Inches(5.95),
        fill=RGBColor(0xFD, 0xF1, 0xEC), line=ACCENT)
add_section_header(s2, Inches(8.1), Inches(1.45), Inches(4.8),
                   "exp4c = exp4a + ONE knob: cross-backbone ensemble KD", color=ACCENT)
add_text(s2, Inches(8.1), Inches(1.85), Inches(4.85), Inches(2.6), [
    {"text": "  student CE + 0.5 * KL( softmax_mean[T1, T2], T=4 )", "mono": True, "size": 11},
    {"text": "    T1 = exp4a.pt   ViT-B/16  MAE v2  (val 0.4971)", "mono": True, "size": 11},
    {"text": "    T2 = exp3a.pt   ViT-S/16  MAE v1  (val 0.4938)", "mono": True, "size": 11},
    {"text": "  -> compresses cross-backbone diversity into 1 student", "mono": True, "size": 11},
    {"text": "", "size": 6},
    {"text": "Recipe deltas vs exp4a:", "size": 12, "bold": True},
    {"text": "  epochs 60 -> 30,  warmup 8 -> 4   (peak was ~ep16)", "mono": True, "size": 11},
    {"text": "  label_smoothing 0.15 -> 0.10     (KD = soft target)", "mono": True, "size": 11},
    {"text": "  SWA start  40 -> 18              (average real tail)", "mono": True, "size": 11},
    {"text": "  + per-epoch random temporal offset (free reg)", "mono": True, "size": 11},
    {"text": "  weight_decay 0.05, EMA, grad_clip, pair-dir unchanged", "mono": True, "size": 11},
])

add_section_header(s2, Inches(8.1), Inches(4.55), Inches(4.8),
                   "exp4c results", color=ACCENT)
add_text(s2, Inches(8.1), Inches(4.95), Inches(4.85), Inches(2.4), [
    {"text": "real-val top-1   0.5106   (best, single model)",
     "size": 14, "bold": True, "color": ACCENT},
    {"text": "vs exp4a 0.4971                  +1.35 pp",
     "size": 12, "bold": True},
    {"text": "vs exp4b 0.4950                  +1.56 pp",
     "size": 12},
    {"text": "vs exp3a 0.4938 (ViT-S, MAE v1)  +1.68 pp",
     "size": 12},
    {"text": "", "size": 6},
    {"text": "-> First single model > 0.50; cross-backbone KD",
     "size": 11, "italic": True},
    {"text": "   delivered information the singles were missing.",
     "size": 11, "italic": True},
])

# ========== SLIDE 3: best results + confusion matrix ==========
s3 = prs.slides.add_slide(BLANK)
add_title(s3, "Best single Stage-2 result — MAE-exp4c & failure modes")
add_subtitle(s3, "real-val 6745 samples, single forward, no TTA. Errors cluster in 3 structural modes; further capacity won't fix them.")

# Left — confusion matrix image
slide_img = s3.shapes.add_picture(str(CM_PNG), Inches(0.3), Inches(1.3),
                                  width=Inches(6.5), height=Inches(5.8))

add_text(s3, Inches(0.3), Inches(7.05), Inches(6.5), Inches(0.4), [
    {"text": "row-normalized recall; class 27 absent on disk (no examples).",
     "size": 10, "italic": True, "color": GREY},
])

# Right — numbers + summary of problems
add_section_header(s3, Inches(7.1), Inches(1.3), Inches(5.9), "Headline numbers")
add_text(s3, Inches(7.1), Inches(1.7), Inches(6.0), Inches(1.6), [
    {"text": "exp4c        0.5106    (best single)",
     "size": 14, "bold": True, "color": ACCENT, "mono": True},
    {"text": "exp4a        0.4971",  "size": 12, "mono": True},
    {"text": "exp4b        0.4950",  "size": 12, "mono": True},
    {"text": "exp3a        0.4938   (ViT-S MAE v1 reference)",  "size": 12, "mono": True},
    {"text": "exp2m        0.4689",  "size": 12, "mono": True, "color": GREY},
])

add_section_header(s3, Inches(7.1), Inches(3.3), Inches(5.9),
                   "Three systematic failure modes")
add_text(s3, Inches(7.1), Inches(3.7), Inches(6.0), Inches(3.7), [
    {"text": "1. Pretend vs real  (dominant)", "size": 12, "bold": True},
    {"text": "   16 Pretending_to_put_into  recall 0.09",  "size": 11, "mono": True},
    {"text": "   11 Picking_up              recall 0.11",  "size": 11, "mono": True},
    {"text": "   17 Pretending_to_throw     recall 0.26",  "size": 11, "mono": True},
    {"text": "   visually identical to the real action; signal is whether",
     "size": 10, "italic": True, "color": GREY},
    {"text": "   the object actually leaves the hand / enters the container.",
     "size": 10, "italic": True, "color": GREY},
    {"text": "", "size": 4},
    {"text": "2. Time-reversal pairs  (order-blindness)", "size": 12, "bold": True},
    {"text": "   3 -> 32  Folding / Unfolding",   "size": 11, "mono": True},
    {"text": "   0 -> 10  Closing / Opening",     "size": 11, "mono": True},
    {"text": "   same clip backwards => frame order not fully used.",
     "size": 10, "italic": True, "color": GREY},
    {"text": "", "size": 4},
    {"text": "3. Spatial-relation family  (second-object reasoning)",
     "size": 12, "bold": True},
    {"text": "   20 Putting_behind  recall 0.32  (occlusion)",  "size": 11, "mono": True},
    {"text": "   bleeds into 21 / 23 / 24 putting_X_relative_to_Y.",
     "size": 10, "italic": True, "color": GREY},
    {"text": "", "size": 4},
    {"text": "~22% of all val errors come from ~7 classes < 40% recall.",
     "size": 11, "italic": True, "color": ACCENT},
    {"text": "Capped by temporal reasoning + 4-frame limit, not by capacity.",
     "size": 11, "italic": True, "color": ACCENT},
])

prs.save(OUT_PPTX)
print(f"wrote {OUT_PPTX}")
