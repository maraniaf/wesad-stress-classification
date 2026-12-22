"""
Builds the four result figures used in main.pdf from the per-subject numbers printed by the
experiment scripts (models_week3.py, models_stretch.py, analysis_week4.py). The values below are
copied from those console outputs, so the figures can be rebuilt without re-running the models.

    python report_figures/make_report_figures.py   # writes report_fig_*.png into figures/
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")

# palette (reference instance, light mode)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#1b64be", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

# ----------------------------------------------------------------------------- data
subj = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
hr_rise = [4.6, 30.0, 19.0, 26.0, 9.2, 13.3, 20.0, 2.4, 6.9, 50.2, 21.7, 54.6, 1.6, 62.3, 46.6]
base_hr = [72.1, 54.4, 60.3, 62.8, 69.3, 70.6, 70.9, 76.6, 99.1, 74.2, 86.9, 73.2, 82.8, 65.3, 66.1]
bal_acc = [0.50, 0.92, 0.89, 1.00, 0.95, 0.84, 0.91, 0.44, 0.50, 1.00, 0.82, 1.00, 0.73, 1.00, 0.93]

acc = {  # per-subject LOSO accuracy (perceptron / pocket: seed 0)
    "Majority":      [0.64, 0.64, 0.68, 0.68, 0.66, 0.66, 0.63, 0.67, 0.63, 0.63, 0.66, 0.66, 0.63, 0.66, 0.63],
    "Perceptron":    [0.57, 0.79, 0.96, 1.00, 0.83, 0.34, 0.90, 0.63, 0.37, 1.00, 0.79, 1.00, 0.70, 1.00, 0.93],
    "Pocket":        [0.64, 0.86, 0.79, 0.93, 0.86, 0.41, 0.97, 0.67, 0.37, 1.00, 0.90, 1.00, 0.73, 1.00, 0.93],
    "Logistic":      [0.64, 0.93, 0.93, 1.00, 0.93, 0.79, 0.93, 0.59, 0.37, 1.00, 0.76, 1.00, 0.80, 1.00, 0.93],
    "Ridge":         [0.64, 0.93, 0.79, 1.00, 0.93, 0.66, 0.90, 0.67, 0.47, 1.00, 0.97, 1.00, 0.70, 1.00, 0.97],
    "Ridge+RBF":     [0.64, 0.89, 0.93, 1.00, 0.90, 0.83, 0.87, 0.70, 0.37, 0.97, 0.97, 1.00, 0.67, 1.00, 0.97],
    "RBF only":      [0.36, 0.64, 0.96, 0.71, 0.83, 0.34, 0.97, 0.78, 0.20, 0.53, 0.62, 0.97, 0.67, 0.79, 0.80],
    "Lasso":         [0.64, 0.93, 0.75, 1.00, 0.93, 0.93, 0.70, 0.63, 0.37, 1.00, 0.97, 1.00, 0.63, 1.00, 0.97],
}
norm = {  # logistic regression, strict vs per-subject normalization (A: z-score, B: baseline-calibrated)
    "Strict LOSO (train-subject statistics only)": [0.64, 0.93, 0.93, 1.00, 0.93, 0.79, 0.93, 0.59, 0.37, 1.00, 0.76, 1.00, 0.80, 1.00, 0.93],
    "A: per-subject z-score":                      [0.93, 0.93, 1.00, 1.00, 0.97, 0.97, 0.93, 0.96, 0.97, 1.00, 1.00, 1.00, 0.97, 1.00, 1.00],
    "B: baseline-calibrated (5 windows)":          [0.93, 0.93, 1.00, 1.00, 0.97, 1.00, 1.00, 1.00, 0.93, 1.00, 1.00, 1.00, 1.00, 1.00, 0.93],
}
ablation = [  # (section, label, delta accuracy vs all features = 0.841)
    ("Drop one feature", "eda_mean", +0.014), ("Drop one feature", "eda_std", -0.056),
    ("Drop one feature", "temp_mean", 0.000), ("Drop one feature", "temp_std", +0.005),
    ("Drop one feature", "acc_mean", +0.005), ("Drop one feature", "acc_std", -0.011),
    ("Drop one feature", "hr_mean", -0.028),
    ("Drop a signal group", "EDA (2)", -0.100), ("Drop a signal group", "Temperature (2)", 0.000),
    ("Drop a signal group", "Movement (2)", +0.001), ("Drop a signal group", "Heart rate (1)", -0.028),
    ("Use one signal group only", "EDA (2)", -0.106), ("Use one signal group only", "Temperature (2)", -0.152),
    ("Use one signal group only", "Movement (2)", -0.033), ("Use one signal group only", "Heart rate (1)", -0.068),
]

# sanity check on transcription: should be close to the printed rho = +0.84 and -0.18
dev = [abs(base_hr[i] - np.mean(np.delete(base_hr, i))) for i in range(15)]
print("recomputed rho (HR rise, bal.acc): %.2f  (printed +0.84)" % spearmanr(hr_rise, bal_acc)[0])
print("recomputed rho (resting-HR deviation, bal.acc): %.2f  (printed -0.18)" % spearmanr(dev, bal_acc)[0])


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# ------------------------------------------------------------ figure 1: per-subject heatmap
order = np.argsort(hr_rise)
models = list(acc)
M = np.array([[acc[m][i] for m in models] for i in order])
cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
fig, ax = plt.subplots(figsize=(6.5, 4.7))
ax.imshow(M, cmap=cmap, vmin=0.2, vmax=1.0, aspect="auto")
for r in range(M.shape[0]):
    for c in range(M.shape[1]):
        v = M[r, c]
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="#ffffff" if v >= 0.5 else INK)
ax.set_xticks(range(len(models)))
ax.set_xticklabels(models, rotation=0, fontsize=7)
ax.xaxis.tick_top()
ax.set_yticks(range(15))
ax.set_yticklabels([f"S{subj[i]}  (+{hr_rise[i]:.1f} bpm)" for i in order], fontsize=7.5)
ax.set_xticks(np.arange(-.5, M.shape[1], 1), minor=True)
ax.set_yticks(np.arange(-.5, M.shape[0], 1), minor=True)
ax.grid(which="minor", color=SURFACE, lw=2)
ax.tick_params(which="both", length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_ylabel("Held-out subject (heart-rate rise under stress)", color=INK2)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "report_fig_heatmap.png"), dpi=220)
plt.close()

# ------------------------------------------------------------ figure 2: reactivity scatter
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
panels = [
    (axes[0], hr_rise, "Heart-rate rise under stress (bpm)", "Spearman ρ = +0.84", {
        15: (6, 5), 9: (6, -11), 2: (-9, 8), 10: (6, 6), 16: (-14, -13)}),
    (axes[1], dev, "|resting HR − other subjects' mean| (bpm)", "Spearman ρ = −0.18", {
        10: (-26, 7), 3: (-4, -13), 15: (5, 4), 9: (5, 4), 2: (5, 4)}),
]
for ax, xv, xl, rho, offs in panels:
    clean(ax, "both")
    ax.axhline(0.5, color=INK2, lw=1.5, dashes=(6, 4), zorder=1)
    ax.scatter(xv, bal_acc, s=42, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for sid, (dx, dy) in offs.items():
        i = subj.index(sid)
        ax.annotate(f"S{sid}", (xv[i], bal_acc[i]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.5, color=INK)
    ax.set_xlabel(xl)
    ax.set_title(rho, fontsize=8.5, color=INK, loc="left")
axes[0].set_ylabel("LOSO balanced accuracy")
axes[0].set_ylim(0.38, 1.05)
axes[0].text(axes[0].get_xlim()[1], 0.5 + 0.012, "chance (0.50)", ha="right", va="bottom", fontsize=7, color=INK2)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "report_fig_reactivity.png"), dpi=220)
plt.close()

# ------------------------------------------------------------ figure 3: ablation
fig, ax = plt.subplots(figsize=(6.5, 4.3))
clean(ax, "x")
ypos, labels, ticks_sec = [], [], {}
y = 0
sections = []
for sec in dict.fromkeys(s for s, _, _ in ablation):
    rows = [(l, d) for s, l, d in ablation if s == sec]
    sections.append((sec, y))
    y += 1
    for l, d in rows:
        ypos.append(y)
        labels.append((l, d))
        y += 1
    y += 0.6
ypos = np.array(ypos)
vals = np.array([d for _, d in labels])
ax.barh(ypos, vals, height=0.6, color=BLUE, zorder=3)
ax.axvline(0, color=INK2, lw=1.0, zorder=4)
ax.set_yticks(ypos)
ax.set_yticklabels([l for l, _ in labels], fontsize=7.5)
for v, yy in zip(vals, ypos):
    ax.text(v + (0.003 if v >= 0 else -0.003), yy, f"{v:+.3f}", va="center",
            ha="left" if v >= 0 else "right", fontsize=7, color=INK)
for sec, yy in sections:
    ax.text(-0.205, yy, sec, fontsize=8, fontweight="bold", color=INK, va="center", ha="left",
            transform=ax.get_yaxis_transform() if False else ax.transData)
ax.set_xlim(-0.21, 0.04)
ax.set_ylim(y - 0.4, -0.7)
ax.set_xlabel("Change in LOSO accuracy relative to all seven features (0.841)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "report_fig_ablation.png"), dpi=220)
plt.close()

# ------------------------------------------------------------ figure 4: normalization
fig, ax = plt.subplots(figsize=(6.5, 4.0))
clean(ax, "x")
cols = [BLUE, ORANGE, AQUA]
ys = np.arange(15)
strict = np.array(list(norm.values())[0])[order]
a_ = np.array(list(norm.values())[1])[order]
b_ = np.array(list(norm.values())[2])[order]
for k in range(15):
    lo, hi = min(strict[k], a_[k], b_[k]), max(strict[k], a_[k], b_[k])
    ax.plot([lo, hi], [k, k], color=GRID, lw=2, zorder=1, solid_capstyle="round")
for (name, vals_), c, dy in zip(norm.items(), cols, (-0.2, 0.0, 0.2)):   # small vertical offsets keep coinciding markers visible
    ax.scatter(np.array(vals_)[order], ys + dy, s=30, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3, label=name)
ax.set_yticks(ys)
ax.set_yticklabels([f"S{subj[i]}  (+{hr_rise[i]:.1f} bpm)" for i in order], fontsize=7.5)
ax.set_ylim(14.6, -1.2)
ax.set_xlim(0.3, 1.04)
ax.set_xlabel("Per-subject accuracy, logistic regression")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.10), ncol=1, frameon=False, fontsize=7.5,
          handletextpad=0.2, labelcolor=INK, borderaxespad=0)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "report_fig_normalization.png"), dpi=220)
plt.close()
print("figures written to", OUT)
