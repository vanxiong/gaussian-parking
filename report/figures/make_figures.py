"""Generate every vector figure for the report.

All numbers below are copied from the project's own records:
  - docs/OCCUPANCY_EVALUATION.md          (latency, Nov 15 baseline)
  - docs/BUILDING_ABLATION.md             (false-positive class breakdown)
  - stationary-occupancy-ablation-study   (4 poses x 5 conditions x 20 seeds)
Run:  python make_figures.py   (writes PDF for LaTeX and PNG for previewing)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT = Path(__file__).resolve().parent
COL_W = 3.5    # IEEE single-column width, inches
PAGE_W = 7.16  # IEEE two-column (figure*) width, inches

# Reference palette, light mode (print). Three categorical slots max per chart.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#dddcd7"
SURFACE = "#ffffff"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,   # embed TrueType so text stays text
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def clean(ax, grid_axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- pipeline
def pipeline():
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.75))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def region(x, y, w, h, label):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    linewidth=0.6, edgecolor=MUTED, facecolor="#f4f4f1"))
        ax.text(x + 1.0, y + h - 0.9, label, fontsize=6.4, color=INK2, va="top", style="italic")

    def box(x, y, w, h, title, body=""):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    linewidth=0.8, edgecolor=INK2, facecolor=SURFACE))
        if body:
            ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top",
                    fontsize=7, fontweight="bold", color=INK)
            ax.text(x + w / 2, y + h - 4.6, body, ha="center", va="top",
                    fontsize=6.2, color=INK2, linespacing=1.15)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=7, fontweight="bold", color=INK)

    def arrow(p, q, color=INK2, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7,
                                     color=color, linewidth=0.9,
                                     connectionstyle=f"arc3,rad={rad}",
                                     shrinkA=0, shrinkB=0))

    region(0.3, 0.3, 30.7, 39.4, "Windows: Isaac Sim 6.1, PhysX at 60 Hz")
    region(33, 21.5, 31, 18.2, "WSL Ubuntu 24.04: resident CUDA worker")

    box(2, 23.5, 13, 11, "Six cameras", "360° RGB rig\n640×360 each")
    box(16.5, 23.5, 13, 11, "PhysX LiDAR", "360° scans, 10 Hz\ncurrent + 10 past")
    box(2, 11.5, 27.5, 9, "Synchronized capture", "RGB snapshot, registered LiDAR\nsweeps, sparse depth guidance")
    box(2, 3.5, 27.5, 5, "PhysX vehicle + simulator pose")

    box(34.5, 23.5, 16.5, 11, "GaussianFormer3D", "frozen checkpoint\n941 tensors, FP32")
    box(52.5, 23.5, 10.5, 11, "Occupancy", "200×200×16\n0.5 m cells")
    box(67, 23.5, 15, 11, "Semantic soft cost", "obstacle classes,\nconf ≥ 0.35, decayed")

    box(35, 4, 14, 11, "Hard evidence", "current scan only:\nray-carved free\nspace + obstacles")
    box(52, 4, 13.5, 11, "Evidence map", "0.2 m grid:\nfree / obstacle /\nsemantic")
    box(68.5, 4, 13, 11, "Hybrid A*", "footprint check,\nforward + reverse,\nlane costs")
    box(85, 4, 13.5, 11, "Pure pursuit", "speed PI control,\n1 m/s default cap,\nbrakes if stale")
    ax.text(75, 16.0, "CPU planning worker", ha="center", fontsize=6.2, color=INK2, style="italic")

    arrow((8.5, 23.5), (8.5, 20.5))
    arrow((23, 23.5), (23, 20.5))
    arrow((29.5, 17.5), (34.5, 29), color=BLUE, rad=-0.2)
    arrow((51, 29), (52.5, 29), color=BLUE)
    arrow((63, 29), (67, 29), color=BLUE)
    arrow((74.5, 23.5), (60.5, 15), color=BLUE)
    arrow((29.5, 14), (35, 9.5), color=ORANGE, rad=0.2)
    arrow((49, 9.5), (52, 9.5), color=ORANGE)
    arrow((65.5, 9.5), (68.5, 9.5))
    arrow((81.5, 9.5), (85, 9.5))
    # Commands return to the simulated vehicle
    ax.plot([91.75, 91.75, 15.75], [4, 1.6, 1.6], color=INK2, lw=0.9, solid_joinstyle="miter")
    arrow((15.75, 1.6), (15.75, 3.5))
    ax.text(60, 2.05, "steer, throttle, brake, gear", fontsize=6.2, color=INK2, ha="center",
            va="bottom")

    ax.plot([85, 88.5], [33, 33], color=BLUE, lw=1.3)
    ax.text(89.2, 33, "learned path\n(soft cost)", va="center", fontsize=6.2, color=INK)
    ax.plot([85, 88.5], [27, 27], color=ORANGE, lw=1.3)
    ax.text(89.2, 27, "LiDAR path\n(hard limit)", va="center", fontsize=6.2, color=INK)
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------- ablation data
POSES = ["original", "west_aisle", "center_north", "east_aisle"]
POSE_LABEL = {"original": "Original (−5, −2, 0°)", "west_aisle": "West aisle (−12, 0, 0°)",
              "center_north": "Center north (0, 1.5, 90°)", "east_aisle": "East aisle (12, 0, 180°)"}
# Per-pose paired IoU effects (pp) and conditional 95% t intervals over 20 seeds.
EFFECTS = {
    "Simple → realistic cars": [(0.89, 0.11, 1.68), (0.03, -0.40, 0.45), (1.24, 1.05, 1.42), (0.72, 0.29, 1.15)],
    "Building removed (whole scene)": [(-4.37, -5.03, -3.72), (-3.38, -3.80, -2.96), (2.52, 2.18, 2.86), (-2.30, -2.65, -1.95)],
    "Building removed (common region)": [(1.20, 0.88, 1.52), (-0.13, -0.46, 0.19), (1.40, 1.07, 1.74), (-0.07, -0.29, 0.16)],
    "RGB 640×360 → 960×540": [(-3.72, -4.37, -3.07), (-3.44, -3.95, -2.94), (-4.58, -4.79, -4.37), (-6.59, -6.92, -6.25)],
    "11 LiDAR sweeps → current only": [(-0.16, -0.58, 0.26), (0.02, -0.19, 0.23), (-0.03, -0.15, 0.10), (-0.03, -0.31, 0.26)],
}
# Equal-pose means as reported by the study (computed from unrounded values).
REPORTED_MEANS = {"Simple → realistic cars": 0.72, "Building removed (whole scene)": -1.89,
                  "Building removed (common region)": 0.60, "RGB 640×360 → 960×540": -4.58,
                  "11 LiDAR sweeps → current only": -0.05}
# Absolute metrics, mean over 20 seeds (IoU, precision, recall), percent.
ABS = {
    "original": {"simple": (17.48, 25.78, 35.16), "reference": (18.37, 30.33, 31.78),
                 "no_building": (14.00, 15.29, 62.43), "hires": (14.65, 19.71, 36.30),
                 "one_sweep": (18.22, 30.07, 31.59)},
    "west_aisle": {"simple": (14.41, 21.62, 30.15), "reference": (14.43, 22.31, 29.01),
                   "no_building": (11.05, 11.85, 62.13), "hires": (10.99, 14.60, 30.71),
                   "one_sweep": (14.45, 22.38, 28.96)},
    "center_north": {"simple": (12.39, 20.04, 24.53), "reference": (13.63, 23.35, 24.67),
                     "no_building": (16.15, 17.70, 64.84), "hires": (9.05, 12.32, 25.39),
                     "one_sweep": (13.60, 23.30, 24.64)},
    "east_aisle": {"simple": (14.72, 21.70, 31.39), "reference": (15.43, 22.90, 32.14),
                   "no_building": (13.13, 14.03, 67.20), "hires": (8.85, 11.36, 28.58),
                   "one_sweep": (15.41, 22.86, 32.09)},
}


def ablation_effects():
    names = list(EFFECTS)
    fig, axes = plt.subplots(len(names), 1, figsize=(COL_W, 4.1), sharex=True)
    for ax, name in zip(axes, names):
        rows = EFFECTS[name]
        y = np.arange(len(POSES))[::-1]
        for yi, (m, lo, hi) in zip(y, rows):
            ax.plot([lo, hi], [yi, yi], color=BLUE, lw=1.3, solid_capstyle="round")
            ax.plot([m], [yi], "o", ms=3.6, color=BLUE, mec=SURFACE, mew=0.6)
        mean = REPORTED_MEANS[name]
        ax.axvline(0, color=INK2, lw=0.6)
        ax.axvline(mean, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
        ax.set_yticks(y)
        ax.set_yticklabels([p.replace("_", " ") for p in POSES], fontsize=6.4)
        ax.set_ylim(-0.7, len(POSES) - 0.3)
        ax.set_title(f"{name}   (mean {mean:+.2f} pp)", loc="left", fontsize=7.2,
                     color=INK, pad=2)
        clean(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[-1].set_xlabel("Change in occupied IoU (percentage points)")
    axes[-1].set_xlim(-7.3, 3.3)
    fig.tight_layout(h_pad=0.35)
    save(fig, "fig_ablation_effects")


def precision_recall():
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    # Iso-IoU curves: IoU = 1 / (1/P + 1/R - 1)
    r = np.linspace(0.05, 0.75, 300)
    for iou in (0.10, 0.15, 0.20):
        p = 1 / (1 / iou - 1 / r + 1)
        ok = (p > 0) & (p < 0.40)
        ax.plot(r[ok] * 100, p[ok] * 100, color=GRID, lw=0.8, zorder=1)
        k = np.argmin(np.abs(r[ok] * 100 - 70))
        ax.text(r[ok][k] * 100 + 0.5, p[ok][k] * 100 + 0.4, f"IoU {int(iou*100)}%",
                fontsize=6, color=MUTED, ha="left", va="bottom")
    groups = [
        ("Other conditions (simple cars, current sweep)", ["simple", "one_sweep"], MUTED, "o", 3.4),
        ("Reference (realistic, building, 640, 11 sweeps)", ["reference"], INK, "s", 4.0),
        ("Building removed (whole scene)", ["no_building"], BLUE, "o", 4.2),
        ("RGB 960×540", ["hires"], ORANGE, "D", 3.8),
    ]
    for label, keys, color, marker, ms in groups:
        xs = [ABS[p][k][2] for p in POSES for k in keys]
        ys = [ABS[p][k][1] for p in POSES for k in keys]
        ax.plot(xs, ys, marker, color=color, ms=ms, mec=SURFACE, mew=0.6, ls="none",
                label=label, zorder=3)
    ax.set_xlabel("Recall (%)")
    ax.set_ylabel("Precision (%)")
    ax.set_xlim(20, 72)
    ax.set_ylim(8, 41)
    clean(ax, "both")
    ax.legend(loc="upper right", frameon=False, handletextpad=0.3, borderaxespad=0.1,
              labelspacing=0.3)
    save(fig, "fig_precision_recall")


def latency():
    rows = [
        ("Forward pass + argmax\n(CUDA-synchronized)", 197.3, 216.8),
        ("Input read + preprocess", 103.2, 133.2),
        ("Saved-input pipeline\n(read → infer → CPU)", 311.9, 336.0),
        ("Live: capture → accepted\nresult in the simulator", 816.7, 863.8),
    ]
    fig, ax = plt.subplots(figsize=(COL_W, 1.75))
    y = np.arange(len(rows))[::-1]
    for yi, (label, med, p95) in zip(y, rows):
        ax.barh(yi, med, height=0.55, color=BLUE, edgecolor="none")
        ax.plot([med, p95], [yi, yi], color=INK2, lw=0.8)
        ax.plot([p95], [yi], "|", color=INK2, ms=6, mew=0.8)
        ax.text(p95 + 12, yi, f"{med:.0f} ms (p95 {p95:.0f})", va="center", fontsize=6.6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.6)
    ax.set_xlim(0, 1080)
    ax.set_xlabel("Latency (ms): bar = median, whisker = p95")
    clean(ax, "x")
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_latency")


def false_positive_classes():
    classes = ["Driveable\nsurface", "Car", "Manmade", "Sidewalk", "Traffic\ncone", "Other"]
    whole = [39.16, 21.49, 18.81, 8.77, 6.54, 100 - (39.16 + 21.49 + 18.81 + 8.77 + 6.54)]
    former = [58.02, 6.13, 24.01, 11.85, 0.0, 0.0]
    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    x = np.arange(len(classes))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, whole, w, color=BLUE, label="All false positives")
    ax.bar(x + w / 2 + 0.01, former, w, color=ORANGE, label="Inside former building volume")
    for xi, v in zip(x, whole):
        if v >= 15:
            ax.text(xi - w / 2, v + 1, f"{v:.0f}", ha="center", fontsize=6.2, color=INK)
    for xi, v in zip(x, former):
        if v >= 15:
            ax.text(xi + w / 2, v + 1, f"{v:.0f}", ha="center", fontsize=6.2, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=6.6)
    ax.set_ylabel("Share of false positives (%)")
    ax.set_ylim(0, 66)
    clean(ax, "y")
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig_fp_classes")


if __name__ == "__main__":
    pipeline()
    ablation_effects()
    precision_recall()
    latency()
    false_positive_classes()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.pdf")))
