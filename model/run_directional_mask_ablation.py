"""批量运行 HydroTransformer 的 Directional Attention Mask 消融实验。

固定标准主模型核心模块全部开启（use_rope、use_relative_value、predict_coefficient
与三个全局条件路径为 True；shared_coefficient 与 Gated Attention / QUEST / Derf
为 False），仅改变 directional_attention_mode（none / hard / soft）与 soft 惩罚函数
（relu / squared_relu / log1p_relu），在 sample 和 plant_count 两种 5 折交叉验证
划分下共用同一切分清单，自动输出 comparison.csv、comparison.md 及双向指标对比图。
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import run_ablation as base_runner
from model.models.attention import (
    DEFAULT_DIRECTIONAL_SOFT_ACTIVATION,
    DIRECTIONAL_ATTENTION_MODES,
    DIRECTIONAL_SOFT_ACTIVATIONS,
)
from model.models.model import MODERN_COMPONENT_DEFAULTS
from model.training.config import load_config
from model.training.split_manifest import make_split_manifest


# 所有 CLI 默认参数、固定开关与实验矩阵集中在文件开头，便于核对与覆盖。
DEFAULT_CONFIG_PATH = base_runner.DEFAULT_CONFIG_PATH
DEFAULT_OUTPUT_ROOT = REPO_ROOT.parent / "ablation_291_directional_mask"
DEFAULT_PYTHON = base_runner.DEFAULT_PYTHON
DEFAULT_DATA = None
DEFAULT_DEVICE = None
DEFAULT_MAX_EPOCHS = None
DEFAULT_BATCH_SIZE = None
DEFAULT_SEED = None
DEFAULT_N_SPLITS = None
DEFAULT_SOFT_STRENGTH = None
DEFAULT_DRY_RUN = False
DEFAULT_SUMMARIZE_ONLY = False
DEFAULT_FAIL_FAST = False
DEFAULT_QUIET = False
DEFAULT_RERUN_COMPLETED = False

SPLIT_MODES = base_runner.SPLIT_MODES
TRANSFORMER_ESTIMATOR = base_runner.TRANSFORMER_ESTIMATOR
SHARED_SPLITS_NAME = base_runner.SHARED_SPLITS_NAME
MANIFEST_NAME = base_runner.MANIFEST_NAME
CONFIG_NAME = base_runner.CONFIG_NAME
STATE_NAME = base_runner.STATE_NAME
LOG_NAME = base_runner.LOG_NAME
ARTIFACTS_NAME = base_runner.ARTIFACTS_NAME
MANIFEST_KIND = "hydrotransformer_directional_mask_ablation_v1"

# 复用底层无状态工具，不修改 model/run_ablation.py，避免破坏旧批次的代码指纹。
timestamp = base_runner.timestamp
read_json = base_runner.read_json
write_json = base_runner.write_json
sha256 = base_runner.sha256
fingerprint = base_runner.fingerprint
batch_lock = base_runner.batch_lock
execute_training = base_runner.execute_training
finite_metric = base_runner.finite_metric

# A 方案固定模型开关：标准主模型核心模块全开，共享系数与三项新组件保持关闭。
FIXED_MODEL_SWITCHES: dict[str, bool] = {
    "use_rope": True,
    "use_relative_value": True,
    "predict_coefficient": True,
    "use_conditional_layernorm": True,
    "condition_value_on_global": True,
    "condition_relative_value_on_global": True,
    "shared_coefficient": False,
    **{key: False for key in MODERN_COMPONENT_DEFAULTS},
}

# 五组 mask 配置：(后缀名, directional_attention_mode, directional_soft_activation)。
MASK_VARIANTS: tuple[tuple[str, str, str | None], ...] = (
    ("none", "none", None),
    ("hard", "hard", None),
    ("soft_relu", "soft", "relu"),
    ("soft_squared_relu", "soft", "squared_relu"),
    ("soft_log1p_relu", "soft", "log1p_relu"),
)
MASK_LABELS: dict[tuple[str, str | None], str] = {
    ("none", None): "无屏蔽（none）",
    ("hard", None): "硬屏蔽（hard）",
    ("soft", "relu"): "软惩罚（soft · relu）",
    ("soft", "squared_relu"): "软惩罚（soft · squared_relu）",
    ("soft", "log1p_relu"): "软惩罚（soft · log1p_relu）",
}

for _suffix, _mode, _activation in MASK_VARIANTS:
    if _mode not in DIRECTIONAL_ATTENTION_MODES:
        raise ValueError(f"非法 directional_attention_mode：{_mode!r}")
    if _mode == "soft" and _activation not in DIRECTIONAL_SOFT_ACTIVATIONS:
        raise ValueError(f"非法 directional_soft_activation：{_activation!r}")


def case_specs() -> list[dict[str, Any]]:
    """生成 2 种划分 × 5 种 directional mask 的 10 个独立工况定义。"""
    return [
        {
            "case_id": f"{split}__mask_{suffix}",
            "split_mode": split,
            "estimator": TRANSFORMER_ESTIMATOR,
            "directional_attention_mode": mode,
            "directional_soft_activation": activation,
        }
        for split in SPLIT_MODES
        for suffix, mode, activation in MASK_VARIANTS
    ]


def validate_output_root(root: Path) -> None:
    """确认 root 是独立空目录或本脚本已有批次，拒绝覆盖仓库或其他批次目录。"""
    if root == REPO_ROOT or REPO_ROOT.is_relative_to(root):
        raise ValueError("输出必须为独立子文件夹，不能使用仓库或其祖先目录本身。")
    if root.exists():
        if not root.is_dir() or root.is_symlink():
            raise ValueError(f"批次根目录必须为普通目录：{root}")
        entries = [path for path in root.iterdir() if path.name != ".batch.lock"]
        if entries and read_json(root / MANIFEST_NAME).get("kind") != MANIFEST_KIND:
            raise ValueError(f"输出目录非空且不是本脚本的批次，请另选 --output-dir：{root}")
    root.mkdir(parents=True, exist_ok=True)


def _validate_soft_strength(value: object) -> float:
    """校验 directional_soft_strength 为有限非负数值且非布尔值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"directional_soft_strength 必须是有限非负数，当前收到 {value!r}。")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"directional_soft_strength 必须是有限非负数，当前收到 {value!r}。")
    return numeric


def build_plan(arguments: argparse.Namespace) -> dict[str, Any]:
    """读取基准 YAML 并应用 CLI 覆盖项，返回带共享划分与代码指纹的批次计划。"""
    config = load_config(arguments.config)
    config["mode"] = "cv"
    cases = case_specs()

    # 先应用 --data 覆盖，再统一校验 dataset_path 与 physics_config_path 为非空字符串路径。
    if arguments.data is not None:
        config["data"]["dataset_path"] = str(arguments.data.expanduser().resolve())
    for key in ("dataset_path", "physics_config_path"):
        raw_value = config["data"].get(key)
        if not isinstance(raw_value, str) or not raw_value.strip():
            raise ValueError(f"data.{key} 必须为非空文件路径，不能为 null 或空白字符串。")
        path = Path(raw_value).expanduser()
        config["data"][key] = str((path if path.is_absolute() else REPO_ROOT / path).resolve())

    for argument, key in (("device", "device"), ("max_epochs", "max_epochs"), ("batch_size", "batch_size")):
        value = getattr(arguments, argument)
        if value is not None:
            config["training"][key] = value
    if arguments.seed is not None:
        config["seed"] = arguments.seed
    if arguments.n_splits is not None:
        config["cross_validation"]["n_splits"] = arguments.n_splits

    soft_strength = (
        arguments.soft_strength
        if arguments.soft_strength is not None
        else config["model"]["directional_soft_strength"]
    )
    config["model"]["directional_soft_strength"] = _validate_soft_strength(soft_strength)
    config["output"]["artifact_dir"] = "<每个工况独立指定>"

    # 仅解析轻量元数据生成共享划分，避免在计划阶段加载物理求解器。
    dataset = Path(config["data"]["dataset_path"])
    plant_counts: list[int] = []
    sample_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    with dataset.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                raise ValueError("JSONL 中存在空行。")
            sample = json.loads(line)
            if sample["sample_id"] in sample_ids or not sample["plants"]:
                raise ValueError("数据集存在重复 sample_id 或空植株列表。")
            sample_ids.add(sample["sample_id"])
            plant_counts.append(len(sample["plants"]))
            records.append(sample)

    folds = config["cross_validation"]["n_splits"]
    if isinstance(folds, bool) or not isinstance(folds, int) or not 2 <= folds <= len(set(plant_counts)):
        raise ValueError(f"n_splits 需为 2～不同植株根数组数；当前根数组数为 {len(set(plant_counts))}。")
    if not 0 < config["cross_validation"]["validation_fraction"] < 1:
        raise ValueError("validation_fraction 必须在 0 和 1 之间。")
    for key in ("max_epochs", "batch_size"):
        if isinstance(config["training"][key], bool) or not isinstance(config["training"][key], int) or config["training"][key] <= 0:
            raise ValueError(f"{key} 必须为正整数。")
    if not arguments.python.is_file():
        raise FileNotFoundError(f"Python 解释器不存在：{arguments.python}")

    split_modes = tuple(dict.fromkeys(spec["split_mode"] for spec in cases))
    shared_splits = make_split_manifest(dataset, records, split_modes, config["cross_validation"], int(config["seed"]))

    source_paths = [
        arguments.config.resolve(),
        dataset,
        Path(config["data"]["physics_config_path"]),
        Path(__file__).resolve(),
        Path(base_runner.__file__).resolve(),
        REPO_ROOT / "model" / "train.py",
    ]
    for directory in ("models", "training", "hydro"):
        source_paths.extend((REPO_ROOT / "model" / directory).rglob("*.py"))
    inputs = {str(path.resolve()): sha256(path) for path in sorted(set(source_paths))}
    identity = {
        "base_config": config,
        "input_sha256": inputs,
        "cases": cases,
        "shared_splits": shared_splits,
        "python": str(arguments.python.resolve()),
    }
    return {
        "kind": MANIFEST_KIND,
        "created_at": timestamp(),
        "fingerprint": fingerprint(identity),
        **identity,
        "dataset_sample_count": len(plant_counts),
        "plant_counts": sorted(set(plant_counts)),
        "repository": str(REPO_ROOT),
    }


def case_config(plan: dict[str, Any], spec: dict[str, Any], root: Path) -> dict[str, Any]:
    """根据批次计划和单个工况定义生成完整 YAML 配置，强制锁定非 mask 开关。"""
    config = copy.deepcopy(plan["base_config"])
    config["estimator"] = TRANSFORMER_ESTIMATOR
    config["model"].update(FIXED_MODEL_SWITCHES)
    config["model"]["directional_attention_mode"] = spec["directional_attention_mode"]
    # HydroMultiHeadAttention 在任何模式下都会校验 activation 字符串合法性，
    # 因此 none/hard 统一规范为默认合法值，仅在报表层将其展示为空。
    config["model"]["directional_soft_activation"] = (
        spec["directional_soft_activation"]
        if spec["directional_attention_mode"] == "soft"
        else DEFAULT_DIRECTIONAL_SOFT_ACTIVATION
    )
    config["cross_validation"]["split_mode"] = spec["split_mode"]
    config["cross_validation"]["split_manifest_path"] = str(root / SHARED_SPLITS_NAME)
    config["cross_validation"]["split_manifest_fingerprint"] = fingerprint(plan["shared_splits"])
    config["output"]["artifact_dir"] = str(root / spec["case_id"] / ARTIFACTS_NAME)
    return config


def prepare_batch(root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """在 root 持久化批次清单、公共划分与 10 份工况 YAML，拒绝配置或输入漂移。"""
    old = read_json(root / MANIFEST_NAME)
    if old:
        if old.get("fingerprint") != plan["fingerprint"]:
            raise ValueError("已有批次的数据、配置或训练代码已改变；请使用新的 --output-dir。")
        plan = old
    else:
        write_json(root / MANIFEST_NAME, plan)

    shared_path = root / SHARED_SPLITS_NAME
    if shared_path.exists() and read_json(shared_path) != plan["shared_splits"]:
        raise ValueError("公共数据划分清单已改变，拒绝混用不同划分的实验结果。")
    if not shared_path.exists():
        write_json(shared_path, plan["shared_splits"])

    for spec in plan["cases"]:
        directory = root / spec["case_id"]
        directory.mkdir(exist_ok=True)
        config = case_config(plan, spec, root)
        path = directory / CONFIG_NAME
        if path.exists():
            if yaml.safe_load(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"工况配置被改动，拒绝混入当前批次：{path}")
        else:
            path.write_text(
                "# 自动生成的 Directional Attention Mask 消融工况；仅调整 mask 模式及 soft 函数。\n"
                + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
    return plan


def completed_metrics(root: Path, plan: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """核验某工况已完成全部折、全量重训且配置与清单完全一致，通过后返回 cv_metrics。"""
    directory = root / spec["case_id"]
    state = read_json(directory / STATE_NAME)
    expected = case_config(plan, spec, root)
    if (
        state.get("status") != "completed"
        or state.get("exit_code") != 0
        or state.get("config_fingerprint") != fingerprint(expected)
    ):
        return {}
    artifacts = directory / ARTIFACTS_NAME
    try:
        metrics = read_json(artifacts / "cv_metrics.json")
        resolved = read_json(artifacts / "resolved_config.json")
    except (OSError, ValueError):
        return {}
    checkpoint = artifacts / "final_model.pt"
    if not metrics.get("final_retraining_performed") or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        return {}
    if metrics.get("split_mode") != spec["split_mode"] or len(metrics.get("folds", [])) != expected["cross_validation"]["n_splits"]:
        return {}
    if resolved.get("model") != expected["model"] or resolved.get("seed") != expected["seed"]:
        return {}
    if resolved.get("cross_validation") != expected["cross_validation"] or resolved.get("data") != expected["data"]:
        return {}
    if resolved.get("training") != expected["training"] or resolved.get("output") != expected["output"] or resolved.get("mode") != "cv":
        return {}
    if resolved.get("estimator") != TRANSFORMER_ESTIMATOR:
        return {}
    aggregate = metrics.get("aggregate", {})
    if not isinstance(aggregate, dict) or not all(key in aggregate for key in ("MAPE_D", "R2", "MAPE_coverage", "RMSE_D")):
        return {}
    return metrics


def training_command(python: Path, root: Path, spec: dict[str, Any]) -> list[str]:
    """构造无 shell 拼接的 model.train 参数列表，兼容带空格路径。"""
    directory = root / spec["case_id"]
    return [
        str(python.resolve()),
        "-u",
        "-m",
        "model.train",
        "--mode",
        "cv",
        "--config",
        str(directory / CONFIG_NAME),
        "--artifact-dir",
        str(directory / ARTIFACTS_NAME),
    ]


CSV_COLUMNS = (
    "case_id",
    "split_mode",
    "directional_attention_mode",
    "directional_soft_activation",
    "directional_soft_strength",
    "status",
    "MAPE_D",
    "R2",
    "MAPE_coverage",
    "MAE_D",
    "RMSE_D",
    "sMAPE_D",
    "best_MAPE_D_in_split",
    "best_R2_in_split",
    "fold_count",
    "elapsed_seconds",
    "exit_code",
    "artifacts_dir",
    "log_path",
    "error",
)


def comparison_case_label(row: dict[str, Any]) -> str:
    """由工况的 mask 模式与 soft 惩罚函数生成中文展示标签。"""
    key = (row["directional_attention_mode"], row.get("directional_soft_activation"))
    return MASK_LABELS.get(key, str(row.get("case_id", key)))


def write_comparison(root: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    """把各 mask 工况的状态与合并测试指标原子写入 comparison.csv/.md，并镜像至 artifacts。"""
    soft_strength = plan["base_config"]["model"]["directional_soft_strength"]
    rows: list[dict[str, Any]] = []
    for spec in plan["cases"]:
        directory = root / spec["case_id"]
        state = read_json(directory / STATE_NAME)
        metrics = completed_metrics(root, plan, spec)
        status = state.get("status", "prepared")
        if status == "completed" and not metrics:
            status = "incomplete"
        aggregate = metrics.get("aggregate", {})
        is_soft = spec["directional_attention_mode"] == "soft"
        rows.append(
            {
                "case_id": spec["case_id"],
                "split_mode": spec["split_mode"],
                "directional_attention_mode": spec["directional_attention_mode"],
                "directional_soft_activation": spec["directional_soft_activation"] if is_soft else None,
                "directional_soft_strength": soft_strength if is_soft else None,
                "status": status,
                **{
                    key: finite_metric(aggregate.get(key))
                    for key in ("MAPE_D", "R2", "MAPE_coverage", "MAE_D", "RMSE_D", "sMAPE_D")
                },
                "best_MAPE_D_in_split": False,
                "best_R2_in_split": False,
                "fold_count": len(metrics["folds"]) if metrics else None,
                "elapsed_seconds": state.get("elapsed_seconds"),
                "exit_code": state.get("exit_code"),
                "artifacts_dir": str(directory / ARTIFACTS_NAME),
                "log_path": str(directory / LOG_NAME),
                "error": state.get("error", ""),
            }
        )

    # 仅在同一划分内标注最优值；sample 与 plant_count 衡量的泛化任务不同。
    for split in dict.fromkeys(row["split_mode"] for row in rows):
        for metric, choose in (("MAPE_D", min), ("R2", max)):
            available = [
                row for row in rows
                if row["split_mode"] == split and row["status"] == "completed" and row[metric] is not None
            ]
            if available:
                best = choose(row[metric] for row in available)
                for row in available:
                    row[f"best_{metric}_in_split"] = row[metric] == best

    csv_path = root / "comparison.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)

    lines = [
        f"# {len(rows)} 工况 Directional Attention Mask 消融比较",
        "",
        "MAPE_D 单位为 %，越小越好；R² 越大越好。指标取 cv_metrics.json 的 aggregate。",
        "固定标准主模型核心开关全开（RoPE、relative value、全局条件路径、predict_coefficient=True；shared_coefficient 与 Gated Attention / QUEST / Derf 为 False）。",
        "仅比较 directional_attention_mode（none / hard / soft）及 soft 惩罚函数（relu / squared_relu / log1p_relu），所有工况共用公共划分清单。",
        "",
        f"数据：{plan['base_config']['data']['dataset_path']}；样本 {plan['dataset_sample_count']}；"
        f"seed={plan['base_config']['seed']}；折数={plan['base_config']['cross_validation']['n_splits']}；"
        f"soft_strength={soft_strength:g}。",
        "",
        "| 划分 | Mask 模式 | Soft 惩罚函数 | Soft 强度 | 状态 | MAPE_D (%) ↓ | RMSE_D (N) ↓ | R² ↑ | 产物 |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        mape = "—" if row["MAPE_D"] is None else f"{row['MAPE_D']:.6f}"
        r2 = "—" if row["R2"] is None else f"{row['R2']:.6f}"
        if row["best_MAPE_D_in_split"]:
            mape = f"**{mape}**"
        if row["best_R2_in_split"]:
            r2 = f"**{r2}**"
        rmse = "—" if row["RMSE_D"] is None else f"{row['RMSE_D']:.6f}"
        activation = "—" if row["directional_soft_activation"] is None else str(row["directional_soft_activation"])
        strength = "—" if row["directional_soft_strength"] is None else f"{float(row['directional_soft_strength']):g}"
        lines.append(
            f"| {row['split_mode']} | {row['directional_attention_mode']} | {activation} | {strength} | "
            f"{row['status']} | {mape} | {rmse} | {r2} | [artifacts]({row['case_id']}/{ARTIFACTS_NAME}/) |"
        )

    markdown = root / "comparison.md"
    temporary = markdown.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(markdown)

    comparison_dir = root / ARTIFACTS_NAME
    comparison_dir.mkdir(exist_ok=True)
    (comparison_dir / "comparison.csv").write_bytes(csv_path.read_bytes())
    (comparison_dir / "comparison.md").write_text("\n".join(lines).replace("](", "](../") + "\n", encoding="utf-8")
    return rows


def write_comparison_plots(root: Path, rows: list[dict[str, Any]]) -> None:
    """为 root/artifacts 绘制 5 项指标的双向柱状图（左 sample，右 plant_count）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    destination = root / ARTIFACTS_NAME
    destination.mkdir(exist_ok=True)
    paired: dict[tuple[str, str | None], dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row["status"] != "completed" or row["split_mode"] not in SPLIT_MODES:
            continue
        identity = (row["directional_attention_mode"], row.get("directional_soft_activation"))
        paired.setdefault(identity, {})[row["split_mode"]] = row

    ordered_keys = [(mode, activation) for _, mode, activation in MASK_VARIANTS if (mode, activation) in paired]
    font_settings = {"font.sans-serif": list(base_runner.COMPARISON_FONT_FAMILIES), "axes.unicode_minus": False}
    with plt.rc_context(font_settings):
        for metric, title in base_runner.COMPARISON_METRICS:
            available = [
                paired[key] for key in ordered_keys
                if any(finite_metric(row.get(metric)) is not None for row in paired[key].values())
            ]
            if not available:
                continue
            values = [
                finite_metric(row.get(metric)) for pair in available for row in pair.values()
                if finite_metric(row.get(metric)) is not None
            ]
            minimum, maximum = min(values), max(values)
            baseline = 0.0
            if minimum < baseline:
                baseline = minimum - max(maximum - minimum, abs(minimum)) * base_runner.COMPARISON_NEGATIVE_MARGIN
            span = maximum - baseline or 1.0
            height = max(
                base_runner.COMPARISON_FIGURE_SIZE[1],
                len(available) * base_runner.COMPARISON_ROW_HEIGHT + base_runner.COMPARISON_VERTICAL_PADDING,
            )
            figure, axis = plt.subplots(figsize=(base_runner.COMPARISON_FIGURE_SIZE[0], height))
            try:
                for split, direction in (("sample", -1), ("plant_count", 1)):
                    for index, pair in enumerate(available):
                        value = finite_metric(pair.get(split, {}).get(metric))
                        if value is None:
                            axis.text(
                                direction * span * base_runner.COMPARISON_LABEL_OFFSET,
                                index,
                                "—",
                                ha="right" if direction < 0 else "left",
                                va="center",
                            )
                            continue
                        endpoint = direction * (value - baseline)
                        axis.barh(
                            index,
                            endpoint,
                            height=base_runner.COMPARISON_BAR_HEIGHT,
                            color=base_runner.COMPARISON_COLORS[split],
                        )
                        axis.annotate(
                            f"{value:.4g}",
                            xy=(endpoint, index),
                            xytext=(direction * base_runner.COMPARISON_VALUE_OFFSET_POINTS, 0),
                            textcoords="offset points",
                            ha="right" if direction < 0 else "left",
                            va="center",
                            fontsize=base_runner.COMPARISON_VALUE_FONT_SIZE,
                        )

                ticks = [
                    span * index / base_runner.COMPARISON_TICKS_PER_SIDE
                    for index in range(base_runner.COMPARISON_TICKS_PER_SIDE + 1)
                ]
                positions = [-value for value in reversed(ticks[1:])] + ticks
                axis.set_xticks(positions, labels=[f"{baseline + abs(value):.3g}" for value in positions])
                axis.set_xlim(-span * base_runner.COMPARISON_SIDE_PADDING, span * base_runner.COMPARISON_SIDE_PADDING)
                axis.set_yticks(
                    range(len(available)),
                    labels=[comparison_case_label(next(iter(pair.values()))) for pair in available],
                )
                axis.invert_yaxis()
                axis.axvline(0.0, color="black", linewidth=1.1)
                if baseline < 0:
                    for position in (baseline, -baseline):
                        axis.axvline(position, color="grey", linestyle="--", linewidth=0.8)
                axis.set_title(f"directional_mask · {title}", pad=base_runner.COMPARISON_TITLE_PADDING)
                axis.set_xlabel(f"两侧使用相同刻度；中轴对应 {baseline:.3g}，柱端标注实际数值")
                axis.grid(axis="x", alpha=0.2)
                axis.set_axisbelow(True)
                axis.spines[["top", "right", "left"]].set_visible(False)
                legend_handles = [
                    Patch(
                        facecolor=base_runner.COMPARISON_COLORS[split],
                        label=f"{split}（{'左' if split == 'sample' else '右'}）",
                    )
                    for split in SPLIT_MODES
                ]
                axis.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False)
                figure.tight_layout()
                image_path = destination / f"comparison_{metric}.png"
                temporary = image_path.with_suffix(".png.tmp")
                figure.savefig(temporary, format="png", dpi=base_runner.COMPARISON_DPI)
                temporary.replace(image_path)
            finally:
                plt.close(figure)


def run_cases(root: Path, plan: dict[str, Any], arguments: argparse.Namespace) -> int:
    """按计划串行运行全部工况；默认跳过已完成工况，失败继续，返回 0 或 1。"""
    failed = False
    case_count = len(plan["cases"])
    for number, spec in enumerate(plan["cases"], start=1):
        directory = root / spec["case_id"]
        if not arguments.rerun_completed and completed_metrics(root, plan, spec):
            print(f"[{number}/{case_count}] 跳过已完成：{spec['case_id']}", flush=True)
            continue
        if read_json(root / SHARED_SPLITS_NAME) != plan["shared_splits"]:
            raise ValueError("批次执行期间公共划分清单发生改变，已停止。")
        for path, expected_hash in plan["input_sha256"].items():
            if sha256(Path(path)) != expected_hash:
                raise ValueError(f"批次执行期间输入发生改变，已停止：{path}")

        previous = read_json(directory / STATE_NAME)
        state: dict[str, Any] = {
            "case_id": spec["case_id"],
            "status": "running",
            "started_at": timestamp(),
            "attempt": previous.get("attempt", 0) + 1,
            "config_fingerprint": fingerprint(case_config(plan, spec, root)),
        }
        write_json(directory / STATE_NAME, state)
        write_comparison(root, plan)
        started = time.monotonic()
        print(f"[{number}/{case_count}] 开始：{spec['case_id']}；日志：{directory / LOG_NAME}", flush=True)
        try:
            code = execute_training(training_command(arguments.python, root, spec), directory / LOG_NAME, arguments.quiet)
            state.update(status="completed" if code == 0 else "failed", exit_code=code)
            write_json(directory / STATE_NAME, state)
            if code != 0:
                raise RuntimeError(f"训练进程返回 {code}，请查看 training.log。")
            if not completed_metrics(root, plan, spec):
                raise RuntimeError("进程返回 0，但缺少匹配的完整 CV 指标、配置快照或全量重训模型。")
        except KeyboardInterrupt:
            state.update(status="interrupted", exit_code=130, error="用户中断当前训练；已完成工况保留。")
            raise
        except (OSError, ValueError, RuntimeError) as error:
            failed = True
            state.update(status="failed", error=str(error))
        finally:
            state.update(
                finished_at=timestamp(),
                elapsed_seconds=round(time.monotonic() - started, base_runner.ELAPSED_DECIMALS),
            )
            write_json(directory / STATE_NAME, state)
            write_comparison(root, plan)
        print(f"[{number}/{case_count}] {state['status']}：{spec['case_id']}", flush=True)
        if state["status"] == "failed" and arguments.fail_fast:
            break
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    """创建 CLI 解析器，参数与 model.run_ablation 保持一致并额外支持 --soft-strength。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="所有工况共有的基准 YAML")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="独立批次输出目录")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON, help="启动训练所用 Python；默认当前解释器")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="统一覆盖全部工况的数据集；省略沿用 YAML")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="统一覆盖 device，例如 cuda/cpu/auto")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS, help="统一覆盖最大 epoch 数")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="统一覆盖 batch size")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="全部工况共用的随机种子")
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS, help="统一覆盖交叉验证折数")
    parser.add_argument("--soft-strength", type=float, default=DEFAULT_SOFT_STRENGTH,
                        help="覆盖 soft 模式的惩罚强度 directional_soft_strength（非负数；省略沿用 YAML）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=DEFAULT_DRY_RUN, help="只生成计划、配置和待运行比较表，不训练")
    mode.add_argument("--summarize-only", action="store_true", default=DEFAULT_SUMMARIZE_ONLY, help="只从已有批次重建比较表和对比图，不训练")
    parser.add_argument("--fail-fast", action="store_true", default=DEFAULT_FAIL_FAST, help="单个工况失败后立即停止；默认继续其他工况")
    parser.add_argument("--quiet", action="store_true", default=DEFAULT_QUIET, help="只显示批次进度，完整训练日志仍写文件")
    parser.add_argument("--rerun-completed", action="store_true", default=DEFAULT_RERUN_COMPLETED,
                        help="完整重训已完成工况；训练入口会清理对应 artifacts，请谨慎使用")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口；argv 为参数列表，None 表示从命令行读取。"""
    arguments = build_parser().parse_args(argv)
    root = arguments.output_dir.expanduser().resolve()
    try:
        if arguments.summarize_only and not (root / MANIFEST_NAME).is_file():
            raise FileNotFoundError("批次不存在，不能仅汇总；请先生成计划或开始运行。")
        validate_output_root(root)
        with batch_lock(root):
            if arguments.summarize_only:
                plan = read_json(root / MANIFEST_NAME)
                if plan.get("cases") != case_specs():
                    raise ValueError("批次工况定义与当前 mask 消融矩阵不一致；请使用新的 --output-dir。")
                rows = write_comparison(root, plan)
                if plan["base_config"]["baselines"]["write_plots"]:
                    write_comparison_plots(root, rows)
                print(f"已更新比较表：{root / 'comparison.csv'}")
                return 0
            plan = prepare_batch(root, build_plan(arguments))
            write_comparison(root, plan)
            print(
                f"批次目录：{root}\n样本：{plan['dataset_sample_count']}；{len(plan['cases'])} 工况；"
                f"每工况 {plan['base_config']['cross_validation']['n_splits']} 折及一次全量重训。",
                flush=True,
            )
            if arguments.dry_run:
                for spec in plan["cases"]:
                    print(subprocess.list2cmdline(training_command(arguments.python, root, spec)))
                print("仅生成计划和配置，未启动训练；comparison.csv 的指标待训练后自动填写。")
                return 0
            code = run_cases(root, plan, arguments)
            rows = write_comparison(root, plan)
            if plan["base_config"]["baselines"]["write_plots"]:
                write_comparison_plots(root, rows)
            print(f"批次结束；比较表：{root / 'comparison.csv'}", flush=True)
            return code
    except KeyboardInterrupt:
        print("已停止当前工况；再次使用相同命令会跳过已完成工况，并重新完整训练未完成工况。", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"批量实验失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
