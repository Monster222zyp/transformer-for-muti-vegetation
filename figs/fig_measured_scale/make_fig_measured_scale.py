import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

font_manager.fontManager.addfont(r"C:\Windows\Fonts\msyh.ttc")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Microsoft YaHei", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.0,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#1A1A1A",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
})

with (ROOT / r"physics_discussion_analysis\tables\p1_condition_frame.csv").open(encoding="utf-8") as f:
    conditions = [(int(row["N"]), float(row["U"]), float(row["R"])) for row in csv.DictReader(f)]

plant_counts, speeds, interference = np.array(conditions).T
levels = [4, 5, 6, 8, 10, 12, 18, 20, 22]

fig, ax = plt.subplots(figsize=(5.1, 3.45), dpi=300)
for speed, style, color in [
    (0.2, "-o", "#0072BD"),
    (0.3, "-s", "#D95319"),
    (0.4, "-^", "#77AC30"),
]:
    means = [interference[(speeds == speed) & (plant_counts == level)].mean() for level in levels]
    ax.plot(levels, means, style, color=color, lw=1.6, ms=5.0, label=f"{speed:.1f} m/s")

slope, intercept = np.polyfit(np.log(plant_counts), np.log(interference), 1)
fit_counts = np.linspace(min(levels), max(levels), 200)
ax.plot(
    fit_counts, np.exp(intercept) * fit_counts**slope,
    color="#262626", ls="--", lw=1.6, label=r"$\eta_g \approx 1.88\,N^{-0.514}$",
)

ax.set_axisbelow(True)
ax.grid(True, linestyle="-", color="#CCCCCC", linewidth=0.5, alpha=0.65)
# MathText uses a single font for the text outside the math expression.
ax.set_xlabel(r"群体株数 $N$", fontfamily="Microsoft YaHei")
ax.set_ylabel(r"群体干扰因子 $\eta_g$", fontfamily="Microsoft YaHei")
ax.set_xticks(list(range(4, 23, 2)))
ax.set_xlim(3.1, 22.9)
ax.set_ylim(0.30, 0.96)
ax.tick_params(axis="both", labelsize=9.0)
ax.legend(
    frameon=True, facecolor="white", edgecolor="#4D4D4D",
    framealpha=0.92, fancybox=False, loc="upper right",
)

fig.tight_layout()
for extension in ("pdf", "png"):
    output = HERE / f"fig_measured_scale.{extension}"
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    print("Saved:", output)
plt.close(fig)
