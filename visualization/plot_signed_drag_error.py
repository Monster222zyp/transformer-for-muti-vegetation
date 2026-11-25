"""绘制按样本划分的群体阻力预测误差，比较完整 Transformer、单株力直接求和及三种圆柱模型。"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # 文件输出使用非交互后端，也能在没有桌面的机器上运行。
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator


# 默认从当前项目的同级消融目录读取结果，输出放在该批次已有的汇总图目录中。
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH = REPO_ROOT.parent / "ablation_291"
DEFAULT_DATASET = REPO_ROOT / "datasets" / "towing_291" / "dataset.jsonl"
TARGET_ABSOLUTE_TOLERANCE_N = 1.0e-6  # 允许训练导出时把实测阻力转换为 float32 的舍入误差。
TARGET_RELATIVE_TOLERANCE = 1.0e-6
DEFAULT_OUTPUT_NAME = "sample_signed_drag_error"
DEFAULT_BIN_WIDTH = 2.5  # 每根柱子覆盖的误差范围，单位为百分点，零点居中。
DETAIL_TICK_STEP = 25  # 放大图横轴相邻刻度间隔，单位为百分点。
FULL_TICK_STEP = 100  # 全范围图横轴相邻刻度间隔，单位为百分点。
DEFAULT_DETAIL_LIMITS = (-90, 160)  # 主图放大范围（%），右图始终包含全部观测值。
DEFAULT_DPI = 220  # PNG 的每英寸像素数，SVG 文件可任意放大。
DEFAULT_LAYOUT = "stacked"  # 默认每种方法一行；overlay 可复现原叠绘图。
STACKED_FIGSIZE = (10.8, 5.6)  # 画布宽、高（英寸）；五个面板各约0.7英寸高。
FONT_FAMILIES = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
TRANSFORMER_CASE = "sample__rope_on__relative_value_on"
PHYSICAL_CASES = {
    "Liu–Wang (2024)": "sample__baseline_liu_wang_2024",
    "Etminan (2017)": "sample__baseline_etminan_2017",
    "Sonnenwald (2019)": "sample__baseline_sonnenwald_2019",
}
# 每个方法在两幅视图中使用同一颜色。以轮廓和半透明填充同时显示重叠的柱子。
COLORS = {
    "Liu–Wang (2024)": "#64539C",
    "Etminan (2017)": "#26887B",
    "Sonnenwald (2019)": "#5187BA",
    "Transformer": "#173F59",
    "单株力直接求和": "#C16A28",
}


def load_errors(batch: Path, dataset: Path = DEFAULT_DATASET) -> pd.DataFrame:
    """batch 提供一次消融的测试预测，dataset 提供该次实验的 JSONL 实测标签。按样本编号返回各方法的相对误差（%）。"""
    # 合并的测试预测中，每个样本应仅出现一次。使用样本编号对齐，兼容不同的行顺序。
    artifacts = batch / TRANSFORMER_CASE / "artifacts"
    reference = pd.read_csv(artifacts / "cv_predictions.csv").set_index("sample_id")
    assignments = pd.read_csv(artifacts / "fold_assignments.csv")
    test = assignments.loc[assignments["role"].eq("test")].set_index("sample_id")
    identity = ["source_index", "fold"]
    if (not reference.index.is_unique or not test.index.is_unique
            or not reference[identity].sort_index().equals(test[identity].sort_index())):
        raise ValueError("Transformer 预测与五折留出测试样本清单不一致。")

    # 从选中的 JSONL 提取每个工况的实测阻力。即使整套预测来自同一旧批次，也须与本次数据一致。
    measured = {}
    with dataset.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = record["sample_id"]
            if sample_id in measured:
                raise ValueError(f"数据集包含重复 sample_id：{sample_id}")
            measured[sample_id] = float(record["measurements"]["FX_0"])
    missing = set(measured).difference(reference.index)
    extra = set(reference.index).difference(measured)
    if missing or extra:
        raise ValueError(f"预测与数据集工况 ID 不一致，缺少 {len(missing)} 个，多出 {len(extra)} 个。")

    # 按预测的样本编号重排 JSONL 标签，避免 CSV 行序改变时比较错行。
    target = reference["target_drag"]
    expected = pd.Series(measured).reindex(reference.index)
    same_target = np.isclose(target, expected, rtol=TARGET_RELATIVE_TOLERANCE, atol=TARGET_ABSOLUTE_TOLERANCE_N)
    if not same_target.all():
        raise ValueError(f"预测记录的实测阻力与数据集不符：{reference.index[~same_target][0]}")
    if target.empty or not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("逐样本百分比误差要求每条记录都有有限、正的实测阻力。")
    # isolated_drag 是同一条测试样本各株孤立参考力的总和，单位与实测力一致。
    predictions = {"Transformer": reference["predicted_drag"], "单株力直接求和": reference["isolated_drag"]}
    for label, case in PHYSICAL_CASES.items():
        path = batch / case / "artifacts" / "cv_predictions.csv"
        rows = pd.read_csv(path).set_index("sample_id")
        # 同时核对样本、测试折、原始行号与实测力，防止跨批次或跨划分比较。
        if (not rows["split_mode"].eq("sample").all() or not rows["split_role"].eq("test").all()
                or not rows[identity + ["target_drag"]].sort_index().equals(
                    reference[identity + ["target_drag"]].sort_index())):
            raise ValueError(f"{case} 与 Transformer 的样本、折或实测阻力不一致。")
        predictions[label] = rows["predicted_drag"].reindex(reference.index)

    # 正值代表高估，负值代表低估。拒绝缺失预测，确保每个方法的柱高之和相同。
    forces = pd.DataFrame(predictions)
    if not np.isfinite(forces.to_numpy()).all():
        raise ValueError("预测列存在缺失或无穷值。")
    return forces.sub(target, axis="index").div(target, axis="index") * 100


def plot_stacked(errors, counts, edges, width, output):
    """按方法纵向排图。errors 为逐样本误差，counts/edges 为共用分箱的计数和边界，width 为组距，output 为输出目录。"""
    # 主视图沿用原放大范围，另存线性全范围图。两种视图使用同一组计数与纵轴上限。
    peak = max(hist.max() for hist in counts.values())
    views = [
        ("detail", DEFAULT_DETAIL_LIMITS, DETAIL_TICK_STEP, "主要峰区"),
        ("full", (edges[0], edges[-1]), FULL_TICK_STEP, "完整范围"),
    ]
    for suffix, (left, right), tick_step, title in views:
        fig, axes = plt.subplots(len(counts), 1, sharex=True, sharey=True, figsize=STACKED_FIGSIZE)
        fig.subplots_adjust(left=0.19, right=0.976, top=0.82, bottom=0.155, hspace=0.20)
        axes[0].set_xlim(left, right)
        axes[0].set_ylim(0, peak * 1.08)
        axes[0].xaxis.set_major_locator(MultipleLocator(tick_step))
        axes[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3, integer=True))

        # 每行只绘制一种方法。方法名称位于坐标轴外；放大视图在相应行标明图外样本数。
        for axis, (label, hist) in zip(axes, counts.items()):
            color = COLORS[label]
            axis.set_axisbelow(True)
            axis.grid(axis="both", color="#E0E6E8", linewidth=0.5)
            axis.stairs(hist, edges, fill=True, facecolor=matplotlib.colors.to_rgba(color, 0.53),
                        edgecolor=color, linewidth=0.9)
            axis.axvline(0, color="#404F58", linewidth=0.9, linestyle="--")
            for spine in ("top", "right", "left"):
                axis.spines[spine].set_visible(False)
            axis.spines["bottom"].set_color("#A6B1B6")
            axis.tick_params(axis="both", length=0, pad=3, labelsize=8, labelcolor="#58656C")
            axis.text(-0.054, 0.54, label, transform=axis.transAxes, ha="right", va="center",
                      color=color, fontweight="bold", fontsize=10.5)
            outside = int((~errors[label].between(left, right)).sum())
            if outside:
                axis.text(-0.054, 0.20, f"{outside} 个样本在图外", transform=axis.transAxes,
                          ha="right", va="center", fontsize=8, color="#58656C")

        # 横轴只在最下方标注；共享纵轴的刻度在每行保留，峰高可以直接比较。
        axes[-1].set_xlabel("有符号相对误差（%）", fontsize=11, labelpad=6)
        fig.text(0.19, 0.965, "群体阻力预测的逐样本误差分布", fontsize=17,
                 fontweight="bold", va="top")
        fig.text(0.19, 0.88, f"{title}  ·  每种方法 {len(errors)} 个测试样本  ·  每格 {width:g} 个百分点",
                 color="#495963", fontsize=10)
        fig.text(0.174, 0.84, "样本数", ha="right", fontsize=8, color="#58656C")
        fig.text(0.19, 0.025, "相对误差 =（预测阻力 − 实测阻力）/ 实测阻力 × 100%",
                 color="#495963", fontsize=9)
        for extension in ("png", "svg"):
            path = output / f"{DEFAULT_OUTPUT_NAME}_stacked_{suffix}_{width:g}pp.{extension}"
            fig.savefig(path, dpi=DEFAULT_DPI, facecolor="white")
        plt.close(fig)


def plot_errors(errors: pd.DataFrame, width: float, output: Path, layout: str = DEFAULT_LAYOUT) -> None:
    """errors 存各方法的百分比误差，width 是组距（百分点），output 是输出目录，layout 选择纵向排列或叠绘。"""
    # 选择包含全部数据的整数倍组中心，确保零点是中心，所有方法严格共用同一套边界。
    if not np.isfinite(width) or width <= 0:
        raise ValueError("组距必须是有限正数。")
    values = errors.to_numpy()
    first = int(np.floor(values.min() / width + 0.5))
    last = int(np.floor(values.max() / width + 0.5))
    edges = (np.arange(first, last + 2) - 0.5) * width
    counts = {label: np.histogram(errors[label], bins=edges)[0] for label in COLORS}
    if any(int(hist.sum()) != len(errors) for hist in counts.values()):
        raise ValueError("分箱没有覆盖所有样本。")

    # 所有布局复用字体、计数和同一套分箱边界，切换布局时每根柱子的样本数保持一致。
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT_FAMILIES,
                         "axes.unicode_minus": False, "svg.fonttype": "path", "font.size": 11})
    output.mkdir(parents=True, exist_ok=True)
    if layout == "stacked":
        plot_stacked(errors, counts, edges, width, output)
        return
    # 叠绘模式保留左侧放大峰区与右侧全范围的布局。
    fig, (detail, full) = plt.subplots(1, 2, figsize=(12.5, 5.8), sharey=True,
                                      gridspec_kw={"width_ratios": [2.4, 1]})
    fig.subplots_adjust(top=0.74, bottom=0.20, left=0.075, right=0.975, wspace=0.14)
    for axis in (detail, full):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DCE1E4", linewidth=0.7, linestyle="--")
        for spine in ("top", "right"):
            axis.spines[spine].set_visible(False)
        axis.tick_params(color="#A4ACB2", length=3)
        axis.axvline(0, color="#626E76", linewidth=0.9, linestyle=":", zorder=1)
        # 先统一填色再绘制轮廓，让柱子重叠时仍能看到每个方法的真实计数边界。
        for label, hist in counts.items():
            axis.stairs(hist, edges, fill=True, color=COLORS[label], alpha=0.23, linewidth=0)
        for label, hist in counts.items():
            axis.stairs(hist, edges, color=COLORS[label], linewidth=1.3, baseline=None)
    detail.set_xlim(*DEFAULT_DETAIL_LIMITS)
    full.set_xlim(edges[0], edges[-1])
    # 两个视图范围不同，分别设置刻度，使读者可以在放大图中读出更细的误差位置。
    detail.xaxis.set_major_locator(MultipleLocator(DETAIL_TICK_STEP))
    full.xaxis.set_major_locator(MultipleLocator(FULL_TICK_STEP))
    detail.set_ylim(0, max(hist.max() for hist in counts.values()) * 1.12)
    detail.set_ylabel("样本数（Count）")
    for axis, subtitle in ((detail, "主要峰区"), (full, "完整误差范围")):
        axis.set_title(subtitle, loc="left", fontsize=12, pad=9)
        axis.set_xlabel("有符号相对误差（%）")

    # 图例和统计说明置于绘图区外。标题下方注明每种方法的样本数及组距。
    fig.text(0.075, 0.95, "群体阻力预测的逐样本误差分布", fontsize=19, fontweight="bold", va="top")
    fig.text(0.075, 0.875, f"按样本划分  ·  五折留出测试  ·  每种方法 {len(errors)} 个样本  ·  组距 {width:g} 个百分点",
             color="#495963", fontsize=11)
    handles = [Patch(edgecolor=color, facecolor=matplotlib.colors.to_rgba(color, 0.23), label=label)
               for label, color in COLORS.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.069, 0.854),
               ncol=len(handles), frameon=False, handlelength=1.45, columnspacing=1.7)
    fig.text(0.075, 0.048, "相对误差 =（预测阻力 − 实测阻力）/ 实测阻力 × 100%     ·     负值表示低估，正值表示高估。",
             color="#495963", fontsize=10)
    # 在文件名标明组距，便于同时打开不同版本比较峰形。
    for extension in ("png", "svg"):
        fig.savefig(output / f"{DEFAULT_OUTPUT_NAME}_{width:g}pp.{extension}", dpi=DEFAULT_DPI, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    # 可指定其他同结构批次、输出目录和直方图组距；默认写入本批次的 artifacts。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH, help="消融实验结果目录")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="该批次的 JSONL 数据集，用于核对全部工况 ID 与实测阻力")
    parser.add_argument("--output-dir", type=Path, help="图像输出目录，默认写入批次的 artifacts")
    parser.add_argument("--bin-width", type=float, default=DEFAULT_BIN_WIDTH, help="组距，单位为百分点")
    parser.add_argument("--layout", choices=("stacked", "overlay"), default=DEFAULT_LAYOUT,
                        help="stacked 为五行共轴图，overlay 为多方法叠绘图")
    args = parser.parse_args()
    plot_errors(load_errors(args.batch, args.dataset), args.bin_width, args.output_dir or args.batch / "artifacts", args.layout)
