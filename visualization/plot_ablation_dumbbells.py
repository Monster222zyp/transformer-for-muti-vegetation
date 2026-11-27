"""依据 ablation_291/artifacts/comparison.csv 绘制哑铃对比图（单指标图 + 五指标横向总览图）。

风格与既有 results_models.pdf 保持一致：
- 蓝绿色圆点表示随机工况划分（sample），暖棕色菱形表示按株数留组（plant_count），
  灰线连接同一模型在两种划分下的结果，直观呈现泛化落差；
- 虚线分隔上方 6 个学习模型（Transformer 及 4 种传统机器学习基线）与下方 3 组空间编码消融；
- 每个数据点外侧直接标注精确数值（左点标于左侧、右点标于右侧），避免近距点文字重叠。
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# 默认路径与视觉参数集中声明，便于复现与微调。
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COMPARISON_CSV = REPO_ROOT.parent / "ablation_291" / "artifacts" / "comparison.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "article" / "asserts"
DEFAULT_PNG_DPI = 300

# 字体配置：优先使用 Noto Sans SC / Microsoft YaHei，PDF 嵌入 TrueType（Type 42）。
FONT_FAMILIES = ("Noto Sans SC", "Microsoft YaHei", "SimHei", "DejaVu Sans")

# 颜色与标记：与参考图 results_models.pdf 保持一致并保证白底高对比度。
SAMPLE_COLOR = "#16698A"
SAMPLE_TEXT_COLOR = "#0E4F6A"
COUNT_COLOR = "#B84A0F"
COUNT_TEXT_COLOR = "#8F3606"
CONNECTOR_COLOR = "#A5B1BA"
DIVIDER_COLOR = "#9CA3AF"
GRID_COLOR = "#E5E7EB"
SPINE_COLOR = "#1F2937"

# 9 个模型的固定展示顺序（与论文表 4、表 5 及参考图严格对应）。
MODEL_ROWS: tuple[tuple[str, str], ...] = (
    ("rope_on__relative_value_on", "修正系数模型"),
    ("rope_on__relative_value_on__predict_coefficient_off", "直接预测力"),
    ("baseline_random_forest", "随机森林"),
    ("baseline_mlp", "MLP"),
    ("baseline_ridge", "岭回归"),
    ("baseline_svr", "SVR"),
    ("rope_on__relative_value_off", "仅用 RoPE"),
    ("rope_off__relative_value_on", "仅用相对值"),
    ("rope_off__relative_value_off", "均关闭"),
)
ABLATION_DIVIDER_AFTER_INDEX = 5  # 在 SVR（索引 5）与 仅用 RoPE（索引 6）之间画虚线。


@dataclass(frozen=True)
class MetricSpec:
    """单个评估指标的列映射、标题、格式与坐标轴刻度配置。"""

    column: str
    slug: str
    panel_tag: str
    label: str
    value_format: str
    xlim: tuple[float, float]
    ticks: tuple[float, ...]
    tick_format: str


METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec(
        column="R2",
        slug="r2",
        panel_tag="(a)",
        label=r"$R^2$ ($\uparrow$)",
        value_format="{:.3f}",
        xlim=(-0.25, 1.28),
        ticks=(0.0, 0.25, 0.50, 0.75, 1.00),
        tick_format="{:.2f}",
    ),
    MetricSpec(
        column="MAE_D",
        slug="mae",
        panel_tag="(b)",
        label=r"MAE (N, $\downarrow$)",
        value_format="{:.3f}",
        xlim=(-0.12, 1.15),
        ticks=(0.0, 0.25, 0.50, 0.75, 1.00),
        tick_format="{:.2f}",
    ),
    MetricSpec(
        column="RMSE_D",
        slug="rmse",
        panel_tag="(c)",
        label=r"RMSE (N, $\downarrow$)",
        value_format="{:.3f}",
        xlim=(-0.16, 1.72),
        ticks=(0.0, 0.5, 1.0, 1.5),
        tick_format="{:.1f}",
    ),
    MetricSpec(
        column="MAPE_D",
        slug="mape",
        panel_tag="(d)",
        label=r"MAPE (%, $\downarrow$)",
        value_format="{:.2f}",
        xlim=(-7.5, 62.5),
        ticks=(0, 15, 30, 45),
        tick_format="{:.0f}",
    ),
    MetricSpec(
        column="sMAPE_D",
        slug="smape",
        panel_tag="(e)",
        label=r"sMAPE (%, $\downarrow$)",
        value_format="{:.2f}",
        xlim=(-7.5, 61.5),
        ticks=(0, 15, 30, 45),
        tick_format="{:.0f}",
    ),
)


def load_metric_table(csv_path: Path) -> dict[tuple[str, str], dict[str, float]]:
    """读取 comparison.csv，返回 {(split_mode, suffix): {metric_col: float}}。"""
    if not csv_path.is_file():
        raise FileNotFoundError(f"找不到汇总 CSV：{csv_path}")
    table: dict[tuple[str, str], dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            split_mode = row["split_mode"]
            case_id = row["case_id"]
            prefix = f"{split_mode}__"
            if not case_id.startswith(prefix):
                continue
            suffix = case_id[len(prefix):]
            table[(split_mode, suffix)] = {
                spec.column: float(row[spec.column]) for spec in METRIC_SPECS
            }
    return table


def _configure_style() -> dict[str, object]:
    """返回局部生效的 Matplotlib 字体与排版样式字典。"""
    return {
        "font.family": "sans-serif",
        "font.sans-serif": list(FONT_FAMILIES),
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "stixsans",
    }


def _draw_metric_panel(
    axis: plt.Axes,
    table: dict[tuple[str, str], dict[str, float]],
    spec: MetricSpec,
    *,
    show_ylabels: bool,
    show_panel_tag: bool,
    marker_size: float,
    value_fontsize: float,
    label_offset_pts: float,
    tick_fontsize: float,
    xlabel_fontsize: float,
) -> None:
    """在单个坐标系中绘制一组 9 行哑铃图及外侧数据数值标注。"""
    y_positions = list(range(len(MODEL_ROWS)))
    for y_idx, (suffix, _) in enumerate(MODEL_ROWS):
        sample_val = table[("sample", suffix)][spec.column]
        count_val = table[("plant_count", suffix)][spec.column]

        # 灰色连接线表征同一模型在随机划分与按株数留组间的性能落差。
        axis.plot(
            [sample_val, count_val],
            [y_idx, y_idx],
            color=CONNECTOR_COLOR,
            linewidth=1.8,
            solid_capstyle="round",
            zorder=2,
        )
        axis.scatter(
            sample_val,
            y_idx,
            s=marker_size,
            marker="o",
            color=SAMPLE_COLOR,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )
        axis.scatter(
            count_val,
            y_idx,
            s=marker_size * 0.92,
            marker="D",
            color=COUNT_COLOR,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )

        # 左端点文字置左、右端点文字置右，确保近距或顺序反转（如 SVR）时零重叠。
        points = [
            (sample_val, SAMPLE_TEXT_COLOR),
            (count_val, COUNT_TEXT_COLOR),
        ]
        left_pt, right_pt = (points[0], points[1]) if sample_val <= count_val else (points[1], points[0])

        axis.annotate(
            spec.value_format.format(left_pt[0]),
            xy=(left_pt[0], y_idx),
            xytext=(-label_offset_pts, 0.0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=value_fontsize,
            color=left_pt[1],
            zorder=5,
        )
        axis.annotate(
            spec.value_format.format(right_pt[0]),
            xy=(right_pt[0], y_idx),
            xytext=(label_offset_pts, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=value_fontsize,
            color=right_pt[1],
            zorder=5,
        )

    axis.axhline(
        ABLATION_DIVIDER_AFTER_INDEX + 0.5,
        color=DIVIDER_COLOR,
        linestyle=":",
        linewidth=1.0,
        zorder=1,
    )
    axis.set_xlim(spec.xlim)
    axis.set_xticks(spec.ticks)
    axis.set_xticklabels([spec.tick_format.format(v) for v in spec.ticks], fontsize=tick_fontsize)
    axis.set_ylim(len(MODEL_ROWS) - 0.45, -0.55)
    axis.set_yticks(y_positions)
    if show_ylabels:
        axis.set_yticklabels([label for _, label in MODEL_ROWS], fontsize=tick_fontsize + 0.8)
    # 共享 y 轴时只通过 tick_params 隐藏非首列标签，避免清空共享标签对象。
    axis.tick_params(axis="y", labelleft=show_ylabels)

    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.75, zorder=0)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(SPINE_COLOR)
    axis.spines["left"].set_linewidth(0.9)
    axis.spines["bottom"].set_color(SPINE_COLOR)
    axis.spines["bottom"].set_linewidth(0.9)
    axis.tick_params(axis="both", colors=SPINE_COLOR, length=3.5, width=0.85)

    xlabel = f"{spec.panel_tag}  {spec.label}" if show_panel_tag else spec.label
    axis.set_xlabel(xlabel, fontsize=xlabel_fontsize, labelpad=6, color=SPINE_COLOR)


def _legend_handles(marker_size: float = 6.5) -> list[Line2D]:
    """构造顶部水平图例句柄。"""
    return [
        Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor=SAMPLE_COLOR, markeredgecolor="white", markeredgewidth=0.4,
            markersize=marker_size, label="随机工况划分",
        ),
        Line2D(
            [0], [0], marker="D", linestyle="none",
            markerfacecolor=COUNT_COLOR, markeredgecolor="white", markeredgewidth=0.4,
            markersize=marker_size * 0.92, label="按株数留组",
        ),
    ]


def save_single_metric_figures(
    table: dict[tuple[str, str], dict[str, float]],
    output_dir: Path,
    png_dpi: int = DEFAULT_PNG_DPI,
) -> list[Path]:
    """为 5 项衡量指标分别生成独立的 PDF 与 PNG 哑铃图。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    with plt.rc_context(_configure_style()):
        for spec in METRIC_SPECS:
            fig, ax = plt.subplots(figsize=(5.4, 3.9), facecolor="white")
            try:
                _draw_metric_panel(
                    ax,
                    table,
                    spec,
                    show_ylabels=True,
                    show_panel_tag=False,
                    marker_size=48.0,
                    value_fontsize=8.5,
                    label_offset_pts=5.5,
                    tick_fontsize=9.5,
                    xlabel_fontsize=10.5,
                )
                fig.legend(
                    handles=_legend_handles(marker_size=7.0),
                    loc="upper center",
                    bbox_to_anchor=(0.58, 0.995),
                    ncol=2,
                    frameon=False,
                    fontsize=9.8,
                    handletextpad=0.35,
                    columnspacing=1.5,
                )
                fig.subplots_adjust(left=0.25, right=0.97, top=0.88, bottom=0.16)
                for ext in ("pdf", "png"):
                    path = output_dir / f"results_metric_{spec.slug}.{ext}"
                    fig.savefig(path, dpi=png_dpi, facecolor="white")
                    saved.append(path)
            finally:
                plt.close(fig)
    return saved


def save_horizontal_overview_figure(
    table: dict[tuple[str, str], dict[str, float]],
    output_dir: Path,
    png_dpi: int = DEFAULT_PNG_DPI,
) -> list[Path]:
    """生成将 5 项指标横向并排展示的跨双栏总览哑铃图（PDF + PNG）。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    with plt.rc_context(_configure_style()):
        fig, axes = plt.subplots(
            1,
            len(METRIC_SPECS),
            figsize=(14.8, 4.15),
            sharey=True,
            facecolor="white",
        )
        try:
            for idx, (ax, spec) in enumerate(zip(axes, METRIC_SPECS, strict=True)):
                _draw_metric_panel(
                    ax,
                    table,
                    spec,
                    show_ylabels=(idx == 0),
                    show_panel_tag=True,
                    marker_size=42.0,
                    value_fontsize=8.0,
                    label_offset_pts=4.6,
                    tick_fontsize=9.2,
                    xlabel_fontsize=10.2,
                )
            fig.legend(
                handles=_legend_handles(marker_size=7.0),
                loc="upper center",
                bbox_to_anchor=(0.545, 0.995),
                ncol=2,
                frameon=False,
                fontsize=10.5,
                handletextpad=0.4,
                columnspacing=2.0,
            )
            fig.subplots_adjust(left=0.095, right=0.992, top=0.885, bottom=0.165, wspace=0.075)
            for ext in ("pdf", "png"):
                path = output_dir / f"results_metrics_horizontal.{ext}"
                fig.savefig(path, dpi=png_dpi, facecolor="white")
                saved.append(path)
        finally:
            plt.close(fig)
    return saved


def build_parser() -> argparse.ArgumentParser:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_COMPARISON_CSV, help="ablation comparison.csv 路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="图片输出目录")
    parser.add_argument("--dpi", type=int, default=DEFAULT_PNG_DPI, help="PNG 输出分辨率")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """加载汇总指标并输出 5 张单指标图和 1 张横向总览图。"""
    args = build_parser().parse_args(argv)
    table = load_metric_table(args.csv.expanduser().resolve())
    out_dir = args.output_dir.expanduser().resolve()
    paths = [
        *save_single_metric_figures(table, out_dir, png_dpi=args.dpi),
        *save_horizontal_overview_figure(table, out_dir, png_dpi=args.dpi),
    ]
    print(f"已生成 {len(paths)} 个文件至 {out_dir}：")
    for path in paths:
        print(f"  - {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
