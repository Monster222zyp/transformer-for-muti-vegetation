import csv
from collections import defaultdict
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

TAB = ROOT / r"physics_discussion_analysis\tables"
OUT_PDF = HERE / "fig_measured_speed_exponent_lines.pdf"
OUT_PNG = HERE / "fig_measured_speed_exponent_lines.png"

with open(TAB / "p2_exponents_per_layout_angle.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

by_N = defaultdict(list)
for r in rows:
    by_N[int(r["N"])].append(r)

levels = sorted(by_N.keys())
y_all = [np.mean([float(r["n_meas"]) for r in by_N[n]]) for n in levels]
y_A   = [np.mean([float(r["n_meas"]) for r in by_N[n] if r["cls"].startswith("A")]) for n in levels]
y_B   = [np.mean([float(r["n_meas"]) for r in by_N[n] if r["cls"].startswith("B")]) for n in levels]
y_iso = [np.mean([float(r["n_iso"])  for r in by_N[n]]) for n in levels]

fig, ax = plt.subplots(figsize=(5.1, 3.45), dpi=300)

ax.plot(levels, y_all, "-o", color="#0072BD", lw=1.7, ms=5.0, label="所有平均", zorder=4)
ax.plot(levels, y_A,   "-^", color="#77AC30", lw=1.5, ms=5.0, label="A 类方位", zorder=3)
ax.plot(levels, y_B,   "-s", color="#D95319", lw=1.5, ms=4.8, label="B 类方位", zorder=3)
ax.plot(levels, y_iso, "-D", color="#7E2F8E", lw=1.5, ms=4.5, label="单株基准", zorder=3)
ax.axhline(2.0, color="#262626", ls="--", lw=1.5, label=r"平方律 ($n=2$)", zorder=2)

ax.set_axisbelow(True)
ax.grid(True, linestyle="-", color="#CCCCCC", linewidth=0.5, alpha=0.65)

# MathText uses a single font for the text outside the math expression.
ax.set_xlabel(r"群体株数 $N$", fontfamily="Microsoft YaHei")
ax.set_ylabel(r"速度指数 $n$", fontfamily="Microsoft YaHei")
ax.set_xticks(list(range(4, 23, 2)))
ax.set_xlim(3.1, 22.9)
ax.set_ylim(1.45, 2.15)
ax.set_yticks([1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1])
ax.tick_params(axis="both", labelsize=9.0)

ax.legend(
    frameon=True, facecolor="white", edgecolor="#4D4D4D",
    framealpha=0.92, fancybox=False, ncol=2,
    loc="center right", bbox_to_anchor=(1.0, 0.44),
    handlelength=1.7, columnspacing=0.9,
    prop={"family": "Microsoft YaHei", "size": 8.5},
)

plt.tight_layout()
fig.savefig(OUT_PDF, dpi=220, bbox_inches="tight", facecolor="white")
fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved:", OUT_PDF)
