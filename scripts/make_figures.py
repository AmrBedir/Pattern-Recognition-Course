"""Generate the README figures for the Pattern-Recognition-Course repo.

Usage (from the repo root):
    python scripts/make_figures.py
    python scripts/make_figures.py --svm project-arasl/arasl_svm_model.pkl   # also draws the live prediction demo

The model metrics below were read from the trained models saved by each app
(train via app_*.py with ArASL_Database). The prediction demo needs the SVM model file.
"""
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from skimage.feature import hog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets")
SAMPLES = os.path.join(ROOT, "project-arasl", "sample_data")
TESTS = os.path.join(ROOT, "project-arasl", "test_data")
os.makedirs(OUT, exist_ok=True)

# Reference palette (light mode)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NAVY = "#0d366b"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
})

# Metrics stored inside each trained model (weighted averages, 20% test split, random_state=42)
METRICS = {
    "SVM (RBF, C=10)": {"Accuracy": 96.74, "Precision": 96.78, "Recall": 96.74, "F1-score": 96.75, "images": 38400},
    "k-NN (k=5)": {"Accuracy": 96.01, "Precision": 96.05, "Recall": 96.01, "F1-score": 96.01, "images": 64000},
    "Random Forest (150 trees)": {"Accuracy": 94.21, "Precision": 94.31, "Recall": 94.21, "F1-score": 94.23, "images": 108098},
}
COLORS = [BLUE, ORANGE, AQUA]


def save(fig, name, **kw):
    fig.savefig(os.path.join(OUT, name), dpi=kw.pop("dpi", 150), bbox_inches="tight", pad_inches=0.25, **kw)
    plt.close(fig)
    print("saved", name)


def first_image(folder):
    files = sorted(os.listdir(folder))
    return cv2.imread(os.path.join(folder, files[0]), cv2.IMREAD_GRAYSCALE)


def subtitle(ax, text, y=1.02):
    ax.text(0, y, text, transform=ax.transAxes, color=INK2, fontsize=10)


# ---------- 1. Sample of every class ----------
classes = sorted(d for d in os.listdir(SAMPLES) if os.path.isdir(os.path.join(SAMPLES, d)))
fig, axes = plt.subplots(4, 8, figsize=(13, 7.4))
for ax, c in zip(axes.flat, classes):
    ax.imshow(first_image(os.path.join(SAMPLES, c)), cmap="gray")
    ax.set_title(c, fontsize=11, fontweight="normal", color=INK2, pad=4)
    ax.axis("off")
fig.suptitle("The 32 classes of the ArASL dataset", x=0.02, ha="left", fontsize=17, fontweight="bold")
fig.text(0.02, 0.925, "One 64×64 grayscale sample per Arabic letter sign · 54,049 images in total",
         color=INK2, fontsize=11)
fig.subplots_adjust(top=0.86, hspace=0.35, wspace=0.08)
save(fig, "arasl_classes_grid.png")

# ---------- 2. HOG feature visualisation ----------
picks = ["ain", "jeem", "saad", "waw"]
fig, axes = plt.subplots(2, 4, figsize=(11, 6))
for i, c in enumerate(picks):
    img = cv2.resize(first_image(os.path.join(SAMPLES, c)), (64, 64))
    _, hog_img = hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                     block_norm="L2-Hys", visualize=True)
    axes[0, i].imshow(img, cmap="gray")
    axes[0, i].set_title(c, fontsize=12, fontweight="normal", color=INK2)
    axes[1, i].imshow(hog_img, cmap="magma")
    for a in axes[:, i]:
        a.axis("off")
axes[0, 0].text(-0.12, 0.5, "Input 64×64", transform=axes[0, 0].transAxes, rotation=90,
                va="center", ha="center", color=INK2, fontsize=11)
axes[1, 0].text(-0.12, 0.5, "HOG features", transform=axes[1, 0].transAxes, rotation=90,
                va="center", ha="center", color=INK2, fontsize=11)
fig.suptitle("What the models actually see: HOG features", x=0.02, ha="left", fontsize=16, fontweight="bold")
fig.text(0.02, 0.905, "9 orientations · 8×8-pixel cells · 2×2-cell blocks → a 1,764-number vector per image",
         color=INK2, fontsize=11)
fig.subplots_adjust(top=0.83, hspace=0.12, wspace=0.06)
save(fig, "hog_visualization.png")

# ---------- 3. Model comparison (dot plot, zoomed axis) ----------
metric_names = ["Accuracy", "Precision", "Recall", "F1-score"]
fig, ax = plt.subplots(figsize=(9, 4.2))
offsets = [-0.18, 0, 0.18]
for k, (model, color, off) in enumerate(zip(METRICS, COLORS, offsets)):
    vals = [METRICS[model][m] for m in metric_names]
    ys = np.arange(len(metric_names)) + off
    ax.scatter(vals, ys, s=90, color=color, edgecolor=SURFACE, lw=2, zorder=3, label=model)
    for v, y in zip(vals, ys):
        ax.text(v + 0.12, y, f"{v:.2f}%", va="center", fontsize=9, color=INK2)
ax.set_yticks(range(len(metric_names)), metric_names)
ax.invert_yaxis()
ax.set_xlim(93, 98.2)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncols=3)
ax.set_title("SVM, k-NN and Random Forest on the same HOG features\n", loc="left")
subtitle(ax, "Weighted scores on a 20% held-out test split · axis starts at 93%")
save(fig, "model_comparison.png")

# ---------- 4. Pipeline diagram ----------
steps = [
    ("Hand image", "photo of one\nletter sign"),
    ("Grayscale", "cv2.cvtColor"),
    ("Resize", "64 × 64 pixels"),
    ("HOG", "1,764 shape\nfeatures"),
    ("Classifier", "SVM · k-NN ·\nRandom Forest"),
    ("Prediction", "letter + top-3\nprobabilities"),
]
fig, ax = plt.subplots(figsize=(14, 2.6))
ax.set_xlim(0, len(steps) * 2)
ax.set_ylim(0, 2.6)
ax.axis("off")
for i, (t, d) in enumerate(steps):
    x = i * 2 + 0.15
    fc = BLUE if i in (3, 4) else "white"
    tc = "white" if i in (3, 4) else INK
    dc = "#e8f1fc" if i in (3, 4) else INK2
    ax.add_patch(FancyBboxPatch((x, 0.2), 1.7, 1.9, boxstyle="round,pad=0,rounding_size=0.14",
                                fc=fc, ec=BLUE if i in (3, 4) else GRID, lw=1.2))
    ax.text(x + 0.85, 1.5, t, ha="center", fontsize=12.5, fontweight="bold", color=tc)
    ax.text(x + 0.85, 0.85, d, ha="center", va="center", fontsize=10, color=dc, linespacing=1.4)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 2.0, 1.15), xytext=(x + 1.75, 1.15),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4))
save(fig, "pipeline.png")

# ---------- 6. Banner (1280x640, also usable as the GitHub social preview) ----------
fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
fig.patch.set_facecolor(NAVY)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 12.8)
ax.set_ylim(0, 6.4)
ax.axis("off")
tiles = ["ain", "jeem", "saad", "meem", "waw", "ya"]
for i, c in enumerate(tiles):
    img = cv2.resize(first_image(os.path.join(SAMPLES, c)), (64, 64))
    r, col = divmod(i, 2)
    x0, y0 = 8.75 + col * 1.75, 4.35 - r * 1.75
    ax.imshow(img, cmap="gray", extent=(x0, x0 + 1.55, y0, y0 + 1.55), zorder=2)
    ax.add_patch(FancyBboxPatch((x0, y0), 1.55, 1.55, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="none", ec="#86b6ef", lw=2, zorder=3))
ax.set_xlim(0, 12.8)
ax.set_ylim(0, 6.4)
ax.text(0.8, 4.45, "Pattern Recognition", fontsize=46, fontweight="bold", color="white")
ax.text(0.82, 3.7, "4th Year · University Coursework", fontsize=20, color="#cde2fb")
ax.text(0.82, 2.65, "Project: Arabic Sign Language Recognition", fontsize=16, color="#b7d3f6")
ax.text(0.82, 2.1, "HOG features  ·  SVM  ·  k-NN  ·  Random Forest", fontsize=16, color="#b7d3f6")
ax.text(0.82, 0.8, "Shared free for fellow students", fontsize=14, color="#86b6ef", style="italic")
fig.savefig(os.path.join(OUT, "banner.png"), dpi=100, facecolor=NAVY)
plt.close(fig)
print("saved banner.png")

# ---------- 7. Live prediction demo (needs the SVM model) ----------
parser = argparse.ArgumentParser()
parser.add_argument("--svm", help="path to arasl_svm_model.pkl")
args = parser.parse_args()
if args.svm and os.path.exists(args.svm):
    import joblib
    md = joblib.load(args.svm)
    model, names = md["model"], md["class_names"]
    tests = sorted(os.listdir(TESTS))
    fig, axes = plt.subplots(len(tests), 2, figsize=(9, 2.1 * len(tests)),
                             gridspec_kw={"width_ratios": [1, 2.6]})
    for row, fname in zip(axes, tests):
        img = cv2.imread(os.path.join(TESTS, fname))
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 64))
        feat = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys").reshape(1, -1)
        probs = model.predict_proba(feat)[0]
        top = np.argsort(probs)[::-1][:3]
        true = {"alef": "aleff"}.get(fname.split("-")[0].split(".")[0].lower(),
                                     fname.split("-")[0].split(".")[0].lower())
        row[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        row[0].axis("off")
        row[0].set_title(f"{fname}", fontsize=9.5, fontweight="normal", color=INK2)
        labels = [names[i] for i in top][::-1]
        vals = [probs[i] * 100 for i in top][::-1]
        cols = [AQUA if l == true else "#c9c8c2" for l in labels]
        row[1].barh(labels, vals, color=cols, height=0.55)
        for y, v in enumerate(vals):
            row[1].text(v + 1.5, y, f"{v:.1f}%", va="center", fontsize=9.5, color=INK2)
        row[1].set_xlim(0, 115)
        row[1].tick_params(axis="y", length=0)
        row[1].spines["left"].set_visible(False)
        row[1].set_xticks([])
        row[1].spines["bottom"].set_visible(False)
        ok = names[top[0]] == true
        row[1].set_title(("✓ correct" if ok else "✗ wrong") + f"  (true: {true})", loc="left",
                         fontsize=10.5, color=AQUA if ok else ORANGE)
    fig.suptitle("SVM top-3 predictions on the test images", x=0.02, y=0.985, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.02, 0.935,
             "Green = the true letter · last two are photos from the internet, outside the dataset's style",
             color=INK2, fontsize=10)
    fig.subplots_adjust(top=0.87, hspace=0.6, wspace=0.08)
    save(fig, "prediction_demo.png")
