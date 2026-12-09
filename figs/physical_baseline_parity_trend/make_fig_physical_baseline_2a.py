from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # D:\myfiles\Transformer project（含 physics_discussion_analysis、ablation_* 目录）
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Authentic MATLAB-style plotting parameters
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.linewidth"] = 0.85
plt.rcParams["axes.edgecolor"] = "#1A1A1A"
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["xtick.top"] = True
plt.rcParams["ytick.right"] = True
plt.rcParams["xtick.major.size"] = 3.5
plt.rcParams["ytick.major.size"] = 3.5
plt.rcParams["xtick.major.width"] = 0.75
plt.rcParams["ytick.major.width"] = 0.75

TAB = ROOT / r"physics_discussion_analysis\tables"
ABL = ROOT / r"ablation_291"
OUT_PDF = HERE / "physical_baseline_parity_trend.pdf"
OUT_PNG = HERE / "physical_baseline_parity_trend.png"

with open(TAB / "p1_condition_frame.csv", encoding="utf-8") as f:
    p1 = list(csv.DictReader(f))
for r in p1:
    for k in ["U", "N", "isolated_drag", "predicted_drag", "F"]:
        r[k] = float(r[k])

by_sid = {r["sample_id"]: r for r in p1}
D_STEM = 0.015
nu = 1e-6

for name in ["sonnenwald_2019", "etminan_2017", "liu_wang_2024"]:
    with open(ABL / f"sample__baseline_{name}" / "artifacts" / "cv_predictions.csv", encoding="utf-8") as f:
        for b in csv.DictReader(f):
            sid = b["sample_id"]
            if sid not in by_sid:
                continue
            Ub = float(b["flow_speed"])
            cd_ref = float(b["rigid_cd_reference"])
            u_ref = float(b["rigid_reference_speed_m_s"])
            cd_iso = 1.0 + 10.0 * (Ub * D_STEM / nu) ** (-2.0 / 3.0)
            by_sid[sid][f"F_{name}"] = float(b["predicted_drag"])
            by_sid[sid][f"G_{name}"] = cd_ref * (u_ref ** 2) / (cd_iso * (Ub ** 2))

ABL_FINAL = ROOT / r"ablation_final"
with open(ABL_FINAL / "sample__rope_on__relative_value_on" / "artifacts" / "cv_predictions.csv", encoding="utf-8") as f:
    for b in csv.DictReader(f):
        sid = b["sample_id"]
        if sid in by_sid:
            by_sid[sid]["F_transformer"] = float(b["predicted_drag"])

F_meas = np.array([r["F"] for r in p1])
F_iso = np.array([r["isolated_drag"] for r in p1])
F_tr = np.array([r["F_transformer"] for r in p1])
eta_meas = F_meas / F_iso

def pearson(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

def r2_score(y, yp):
    return float(1.0 - np.sum((y - yp) ** 2) / np.sum((y - np.mean(y)) ** 2))

# Classic MATLAB color palette
models = [
    ("Sonnenwald (2019)", np.array([r["F_sonnenwald_2019"] for r in p1]), np.array([r["G_sonnenwald_2019"] for r in p1]), "#EDB120"),
    ("Etminan (2017)",    np.array([r["F_etminan_2017"] for r in p1]),    np.array([r["G_etminan_2017"] for r in p1]),    "#7E2F8E"),
    ("Liu-Wang (2024)",   np.array([r["F_liu_wang_2024"] for r in p1]),   np.array([r["G_liu_wang_2024"] for r in p1]),   "#77AC30"),
    ("Isolated Sum",      F_iso,                                          np.ones_like(eta_meas),                         "#D95319"),
    ("Ours", F_tr,                                         F_tr / F_iso,                                   "#0072BD"),
]

fig, axes = plt.subplots(2, 5, figsize=(11.4, 4.85), dpi=300)
fig.subplots_adjust(left=0.062, right=0.992, top=0.910, bottom=0.115, wspace=0.23, hspace=0.38)

panel_top = ["(a)", "(b)", "(c)", "(d)", "(e)"]
panel_bot = ["(f)", "(g)", "(h)", "(i)", "(j)"]

for j, (label, fp, ep, col) in enumerate(models):
    r2 = r2_score(F_meas, fp)
    rmse = float(np.sqrt(np.mean((fp - F_meas) ** 2)))
    r_val = pearson(ep, eta_meas)

    # ---- Top Row: Parity Plot ----
    ax = axes[0, j]
    ax.plot([0, 8.2], [0, 8.2], color="#262626", ls="--", lw=1.0, zorder=2)
    ax.fill_between([0, 8.2], [0, 8.2 * 0.85], [0, 8.2 * 1.15], color="#E6E6E6", alpha=0.8, zorder=1)
    ax.scatter(F_meas, fp, s=11, facecolors=col, edgecolors="none", alpha=0.68, zorder=3)

    ax.set_xlim(0, 6.6)
    if j == 3:
        ax.set_ylim(0, 14.8)
        ax.set_yticks([0, 4, 8, 12])
    else:
        ax.set_ylim(0, 8.2)
        ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xticks([0, 2, 4, 6])

    # Clear subplot title with (a)-(e) label
    ax.set_title(f"{panel_top[j]} {label}", fontsize=9.2, fontweight="bold" if j == 4 else "normal", pad=5)

    r2_color = "#A2142F" if r2 < 0 else ("#0072BD" if r2 > 0.9 else "#262626")
    stats_txt = f"$R^2 = {r2:.3f}$\nRMSE $= {rmse:.2f}$ N"
    ax.text(0.05, 0.94, stats_txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=7.8, color=r2_color,
            bbox=dict(boxstyle="square,pad=0.25", fc="white", alpha=0.92, ec="#4D4D4D", lw=0.6))

    if j == 0:
        ax.set_ylabel(r"Predicted Drag $\widehat{F}$ (N)", fontsize=9.0)
    ax.set_xlabel(r"Measured Drag $F$ (N)", fontsize=8.2, labelpad=2)
    ax.tick_params(labelsize=7.8)
    ax.grid(True, linestyle="-", color="#CCCCCC", linewidth=0.5, alpha=0.65)

    # ---- Bottom Row: Interaction Factor Trend (no crosshair dashed lines) ----
    ax2 = axes[1, j]
    ax2.plot([0.2, 1.85], [0.2, 1.85], color="#262626", ls="--", lw=1.0, zorder=2)
    ax2.scatter(eta_meas, ep, s=11, facecolors=col, edgecolors="none", alpha=0.68, zorder=3)

    if np.std(ep) > 1e-6:
        k, b = np.polyfit(eta_meas, ep, 1)
        xx = np.linspace(0.24, 1.24, 30)
        line_col = "#A2142F" if r_val < 0 else "#0072BD"
        ax2.plot(xx, k * xx + b, color=line_col, lw=1.6, zorder=4)

    ax2.set_xlim(0.20, 1.32)
    ax2.set_ylim(0.20, 1.88)
    ax2.set_xticks([0.3, 0.6, 0.9, 1.2])
    ax2.set_yticks([0.4, 0.8, 1.2, 1.6])

    # Clear (f)-(j) subplot label above panel
    ax2.set_title(f"{panel_bot[j]} {label}", fontsize=8.8, fontweight="bold" if j == 4 else "normal", pad=4)

    if j == 3:
        r_txt = r"$\eta_{\mathrm{pred}} \equiv 1$" + "\n(Constant)"
        r_col = "#4D4D4D"
    else:
        dir_txt = "Reversed" if r_val < 0 else "Aligned"
        r_txt = f"$r = {r_val:+.2f}$\n({dir_txt})"
        r_col = "#A2142F" if r_val < 0 else "#0072BD"

    ax2.text(0.95, 0.06, r_txt, transform=ax2.transAxes, va="bottom", ha="right",
             fontsize=7.8, color=r_col, fontweight="bold" if j in (0, 1, 4) else "normal",
             bbox=dict(boxstyle="square,pad=0.25", fc="white", alpha=0.92, ec="#4D4D4D", lw=0.6))

    if j == 0:
        ax2.set_ylabel(r"Predicted Factor $\eta_{\mathrm{pred}}$", fontsize=9.0)
    ax2.set_xlabel(r"Measured Factor $\eta_g$", fontsize=8.2, labelpad=2)
    ax2.tick_params(labelsize=7.8)
    ax2.grid(True, linestyle="-", color="#CCCCCC", linewidth=0.5, alpha=0.65)

fig.savefig(OUT_PDF, bbox_inches="tight")
fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
plt.close(fig)
print("Saved MATLAB-style figure:", OUT_PDF)
