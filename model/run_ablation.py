"""批量运行原有 Transformer 对照或新组件的全组合消融。

所有工况使用公共清单中的相同交叉验证划分。CSV/Markdown 比较表采用合并各折
测试预测后重新计算的 aggregate.MAPE_D、aggregate.R2，不平均各折指标。
legacy 比较位置编码、相对几何、直接力和传统基线。modern 在同样的
sample、plant_count 划分下追加 Gated Attention、QUEST 和 Derf 的组合。
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any, Iterator

import yaml


# 所有 CLI 参数默认值集中在开头；None 表示沿用 base.yaml 的对应设置。
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "model" / "configs" / "base.yaml"
# 两套 291 组实验各自保存新划分与输出，历史模型保留在原批次目录。
DEFAULT_OUTPUT_ROOT = REPO_ROOT.parent / "ablation_final"
DEFAULT_ABLATION_SUITE = "legacy"
MODERN_ABLATION_SUITE = "modern"
DEFAULT_OUTPUT_ROOTS = {
    DEFAULT_ABLATION_SUITE: DEFAULT_OUTPUT_ROOT,
    MODERN_ABLATION_SUITE: REPO_ROOT.parent / "ablation_291_modern",
}
DEFAULT_PYTHON = Path(sys.executable)
DEFAULT_DATA = None
DEFAULT_DEVICE = None
DEFAULT_MAX_EPOCHS = None
DEFAULT_BATCH_SIZE = None
DEFAULT_SEED = None
DEFAULT_N_SPLITS = None
DEFAULT_DRY_RUN = False
DEFAULT_SUMMARIZE_ONLY = False
DEFAULT_FAIL_FAST = False
DEFAULT_QUIET = False
DEFAULT_RERUN_COMPLETED = False

# 固定实验矩阵、持久化文件名与运行参数也集中声明。
SPLIT_MODES = ("sample", "plant_count")
TRANSFORMER_ESTIMATOR = "transformer"
BASELINE_ESTIMATORS = ("mlp", "ridge", "svr", "random_forest",
                       "sonnenwald_2019", "etminan_2017", "liu_wang_2024")
SHARED_SPLITS_NAME = "shared_splits.json"
# 每项依次为 use_rope、use_relative_value、predict_coefficient。
# 原有四组合保留系数预测；最后一项只关闭系数预测，直接输出单株力。
SWITCH_COMBINATIONS = (
    (True, True, True),
    (True, False, True),
    (False, True, True),
    (False, False, True),
    (True, True, False),
)
# 两个实验组都固定开启原有条件路径，其余开关由各工况定义。
FIXED_MODEL_SWITCHES = {
    "use_conditional_layernorm": True,
    "condition_value_on_global": True,
    "condition_relative_value_on_global": True,
}
MANIFEST_NAME = "batch_manifest.json"
CONFIG_NAME = "config.yaml"
STATE_NAME = "run_state.json"
LOG_NAME = "training.log"
ARTIFACTS_NAME = "artifacts"
MANIFEST_KIND = "hydrotransformer_with_baselines_ablation_v3"
HASH_BLOCK_SIZE = 1024 * 1024
CHILD_STOP_TIMEOUT_SECONDS = 15
TIMEZONE_HOURS = 8  # 用户时区 Asia/Hong_Kong。
ELAPSED_DECIMALS = 3
# 比较图使用固定配色和尺寸；所有指标均按各工况真实计算结果展示。
COMPARISON_DPI = 180
COMPARISON_FIGURE_SIZE = (16.0, 5.0)  # 宽度和最小高度，实际高度随工况数增长。
COMPARISON_ROW_HEIGHT = 0.46
COMPARISON_VERTICAL_PADDING = 2.4
COMPARISON_BAR_HEIGHT = 0.65
COMPARISON_SIDE_PADDING = 1.23  # 为柱端的实际数值预留横向空间。
COMPARISON_LABEL_OFFSET = 0.015
COMPARISON_VALUE_OFFSET_POINTS = 4
COMPARISON_VALUE_FONT_SIZE = 9
COMPARISON_TITLE_PADDING = 16
COMPARISON_NEGATIVE_MARGIN = 0.05
COMPARISON_TICKS_PER_SIDE = 4
COMPARISON_COLORS = {"sample": "#0072B2", "plant_count": "#D55E00"}
COMPARISON_FONT_FAMILIES = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans")
COMPARISON_METRICS = (
    ("MAPE_D", "MAPE（%，越小越好）"),
    ("RMSE_D", "RMSE（N，越小越好）"),
    ("MAE_D", "MAE（N，越小越好）"),
    ("sMAPE_D", "sMAPE（%，越小越好）"),
    ("R2", "R²（越大越好）"),
)
CHECKPOINT_DIGEST_CACHE_SIZE = 128  # 同一份已完成模型反复更新比较表时无需重复读大型森林文件。
# 使用训练入口相同的配置补全逻辑，不另维护一份训练默认参数。
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from model.models.model import MODERN_COMPONENT_DEFAULTS
from model.training.config import load_config
from model.training.split_manifest import make_split_manifest


MODERN_COMPONENT_LABELS = {
    "use_gated_attention": "Gated Attention",
    "use_quest": "QUEST",
    "use_derf": "Derf",
}
CSV_COLUMNS = (
    "case_id", "split_mode", "estimator", "use_rope", "use_relative_value", "predict_coefficient", "shared_coefficient",
    *MODERN_COMPONENT_DEFAULTS, "status", "MAPE_D", "R2", "MAPE_coverage", "MAE_D", "RMSE_D",
    "sMAPE_D", "best_MAPE_D_in_split", "best_R2_in_split", "fold_count", "elapsed_seconds",
    "exit_code", "artifacts_dir", "log_path", "error",
)


def timestamp() -> str:
    """返回香港时区的带偏移时间字符串，用于各工况的开始和结束记录。"""
    return datetime.now(timezone(timedelta(hours=TIMEZONE_HOURS))).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    """读取 path 的 JSON 对象；路径不存在时返回空字典，格式损坏时明确报错。"""
    if not path.exists():
        return {}
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"JSON 顶层必须为对象：{path}")
    return result


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """将 payload 原子写入 path，避免中断时留下半份状态或比较结果。"""
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    """分块计算 path 内容的 SHA-256，检查续跑时数据、配置和训练代码是否改变。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(HASH_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(payload: object) -> str:
    """对配置等 JSON 可表达的 payload 生成稳定摘要，不受字典插入顺序影响。"""
    content = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def modern_variant(switches: dict[str, Any]) -> str:
    """用 switches 中已开启的组件生成目录后缀和比较图标签。"""
    return "-".join(key.removeprefix("use_") for key in MODERN_COMPONENT_DEFAULTS if switches[key]) or "original"


def case_specs(suite: str = DEFAULT_ABLATION_SUITE) -> list[dict[str, Any]]:
    """按 suite 生成独立工况定义，保留 legacy 的历史目录名和工况结构。"""
    if suite == MODERN_ABLATION_SUITE:
        # 先加入全部原有工况；全关闭组合与原模型重合，因此只追加七个新组合。
        combinations = [
            dict(zip(MODERN_COMPONENT_DEFAULTS, flags, strict=True))
            for flags in product((False, True), repeat=len(MODERN_COMPONENT_DEFAULTS))
            if any(flags)
        ]
        additional_cases = [
            {"case_id": f"{split}__modern_{modern_variant(switches)}",
             "split_mode": split, "estimator": TRANSFORMER_ESTIMATOR,
             "use_rope": True, "use_relative_value": True, "predict_coefficient": True, **switches}
            for split in SPLIT_MODES for switches in combinations
        ]
        return case_specs(DEFAULT_ABLATION_SUITE) + additional_cases
    if suite != DEFAULT_ABLATION_SUITE:
        raise ValueError(f"未知消融实验组：{suite}")

    transformer_cases = [
        {"case_id": (f"{split}__rope_{'on' if rope else 'off'}__relative_value_{'on' if relative else 'off'}"
                     + ("" if coefficient else "__predict_coefficient_off")),
         "split_mode": split, "estimator": TRANSFORMER_ESTIMATOR,
         "use_rope": rope, "use_relative_value": relative,
         "predict_coefficient": coefficient}
        for split in SPLIT_MODES for rope, relative, coefficient in SWITCH_COMBINATIONS
    ]
    # 每种 baseline 在每种分组方式下只跑一次；不套用 Transformer 专属的注意力开关。
    baseline_cases = [
        {"case_id": f"{split}__baseline_{estimator}", "split_mode": split, "estimator": estimator,
         "use_rope": None, "use_relative_value": None, "predict_coefficient": False}
        for split in SPLIT_MODES for estimator in BASELINE_ESTIMATORS
    ]
    # 每种划分只增加一个共享系数工况，逐株编码与注意力均跳过。
    shared_cases = [
        {"case_id": f"{split}__shared_coefficient", "split_mode": split, "estimator": TRANSFORMER_ESTIMATOR,
         "use_rope": False, "use_relative_value": False, "predict_coefficient": True, "shared_coefficient": True}
        for split in SPLIT_MODES
    ]
    return transformer_cases + baseline_cases + shared_cases


@contextmanager
def batch_lock(root: Path) -> Iterator[None]:
    """为 root 批次加排他文件锁，避免两个运行器同时清理同一工况；进程退出自动解锁。"""
    with (root / ".batch.lock").open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("同一批次已有运行器在执行；请查看已有终端和比较表。") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def validate_output_root(root: Path) -> None:
    """确认 root 是独立的空目录或本脚本已有批次；不接管混有其他文件的目录。"""
    if root == REPO_ROOT or REPO_ROOT.is_relative_to(root):
        raise ValueError("输出必须为独立子文件夹，不能使用仓库或其祖先目录本身。")
    if root.exists():
        if not root.is_dir() or root.is_symlink():
            raise ValueError(f"批次根目录必须为普通目录：{root}")
        entries = [path for path in root.iterdir() if path.name != ".batch.lock"]
        if entries and read_json(root / MANIFEST_NAME).get("kind") != MANIFEST_KIND:
            raise ValueError(f"输出目录非空且不是本脚本的批次，请另选 --output-dir：{root}")
    root.mkdir(parents=True, exist_ok=True)


def build_plan(arguments: argparse.Namespace) -> dict[str, Any]:
    """读取基准配置并应用全工况共有的 CLI 参数，返回完整可复现批次计划。"""
    config = load_config(arguments.config)
    config["mode"] = "cv"
    # 是否需要物理文件由整个实验矩阵决定，不能沿用 base.yaml 的单模型模式：
    # 即使基准配置关闭系数预测，原有消融工况仍必须启用传统单株力。
    cases = case_specs(arguments.suite)
    needs_physics = any(spec["predict_coefficient"] for spec in cases)
    for key in ("dataset_path", "physics_config_path"):
        if key == "physics_config_path":
            if not needs_physics:
                continue
            if config["data"][key] is None:
                raise ValueError("消融批次包含 predict_coefficient=true 工况，data.physics_config_path 不能为 null。")
        path = Path(config["data"][key]).expanduser()
        config["data"][key] = str((path if path.is_absolute() else REPO_ROOT / path).resolve())
    if arguments.data is not None:
        config["data"]["dataset_path"] = str(arguments.data.resolve())
    for argument, key in (("device", "device"), ("max_epochs", "max_epochs"), ("batch_size", "batch_size")):
        value = getattr(arguments, argument)
        if value is not None:
            config["training"][key] = value
    if arguments.seed is not None:
        config["seed"] = arguments.seed
    if arguments.n_splits is not None:
        config["cross_validation"]["n_splits"] = arguments.n_splits
    config["output"]["artifact_dir"] = "<每个工况独立指定>"

    # 只做轻量样本统计，避免准备计划时就加载物理求解器或启动训练。
    dataset = Path(config["data"]["dataset_path"])
    plant_counts = []
    sample_ids = set()
    records = []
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
    # 由同一个函数一次性固定所有 fold 的索引；子进程读取该清单而非分别随机划分。
    split_modes = tuple(dict.fromkeys(spec["split_mode"] for spec in cases))
    shared_splits = make_split_manifest(dataset, records, split_modes, config["cross_validation"], int(config["seed"]))

    # 把训练代码也纳入续跑身份，防止同一比较表混入不同代码或不同数据生成的结果。
    source_paths = [arguments.config.resolve(), dataset, Path(__file__).resolve(),
                    REPO_ROOT / "model" / "train.py", REPO_ROOT / "model" / "baselines.py",
                    REPO_ROOT / "model" / "train_baseline.py", REPO_ROOT / "model" / "evaluate_baseline.py"]
    # 只要任一工况使用传统单株力，就哈希其物理配置，确保续跑不混入其他物理参数。
    if needs_physics:
        source_paths.append(Path(config["data"]["physics_config_path"]))
    for directory in ("models", "training", "hydro"):
        source_paths.extend((REPO_ROOT / "model" / directory).rglob("*.py"))
    inputs = {str(path.resolve()): sha256(path) for path in sorted(set(source_paths))}
    identity = {"suite": arguments.suite, "base_config": config, "input_sha256": inputs, "cases": cases,
                "shared_splits": shared_splits, "python": str(arguments.python.resolve())}
    return {"kind": MANIFEST_KIND, "created_at": timestamp(), "fingerprint": fingerprint(identity),
            **identity, "dataset_sample_count": len(plant_counts), "plant_counts": sorted(set(plant_counts)),
            "python": str(arguments.python.resolve()), "repository": str(REPO_ROOT)}


def case_config(plan: dict[str, Any], spec: dict[str, Any], root: Path) -> dict[str, Any]:
    """由 plan 基准配置和 spec 工况定义生成 YAML 内容；root 为批次输出目录。

    固定的模型布尔开关保持开启，实验开关取工况定义，避免基准 YAML 改变矩阵。
    返回独立配置副本；读取历史计划时，保持缺少新增字段的配置原样以便校验产物。
    """
    config = copy.deepcopy(plan["base_config"])
    config["model"].update(FIXED_MODEL_SWITCHES)
    config["estimator"] = spec["estimator"]
    if spec["estimator"] == TRANSFORMER_ESTIMATOR:
        config["model"]["use_rope"] = spec["use_rope"]
        config["model"]["use_relative_value"] = spec["use_relative_value"]
    for key, default in MODERN_COMPONENT_DEFAULTS.items():
        if key in config["model"] or key in spec:
            config["model"][key] = spec.get(key, default)
    # 历史计划缺少新字段时保留原快照；新计划显式指定每个工况的系数模式。
    if "shared_coefficient" in config["model"] or "shared_coefficient" in spec:
        config["model"]["shared_coefficient"] = spec.get("shared_coefficient", False)
    config["model"]["predict_coefficient"] = spec["predict_coefficient"]
    config["cross_validation"]["split_mode"] = spec["split_mode"]
    config["cross_validation"]["split_manifest_path"] = str(root / SHARED_SPLITS_NAME)
    config["cross_validation"]["split_manifest_fingerprint"] = fingerprint(plan["shared_splits"])
    config["output"]["artifact_dir"] = str(root / spec["case_id"] / ARTIFACTS_NAME)
    return config


def prepare_batch(root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """在 root 保存 plan 和各工况配置；批次身份不一致时拒绝复用，不覆盖旧结果。"""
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
            # 配置与日志放 artifacts 外面；训练入口可以安全清理自己负责的 artifacts。
            path.write_text("# 自动生成的独立消融工况；模型布尔开关由实验矩阵指定，其他参数沿用批次基准。\n" +
                            yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return plan


@lru_cache(maxsize=CHECKPOINT_DIGEST_CACHE_SIZE)
def _checkpoint_digest(path: str, modified_ns: int, size: int) -> str:
    """path 为模型位置；modified_ns/size 构成缓存身份，模型改变后自动重新计算 SHA-256。"""

    return sha256(Path(path))


def completed_metrics(root: Path, plan: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """验证成功状态、配置身份、全部折指标和全量重训产物；不把部分结果视为完成。"""
    directory = root / spec["case_id"]
    state = read_json(directory / STATE_NAME)
    expected = case_config(plan, spec, root)
    if state.get("status") != "completed" or state.get("exit_code") != 0 or state.get("config_fingerprint") != fingerprint(expected):
        return {}
    artifacts = directory / ARTIFACTS_NAME
    try:
        metrics = read_json(artifacts / "cv_metrics.json")
        resolved = read_json(artifacts / "resolved_config.json")
    except (OSError, ValueError):
        return {}
    checkpoint = artifacts / ("final_model.pt" if spec["estimator"] == TRANSFORMER_ESTIMATOR else "final_model.joblib")
    # 固定物理公式保存参数而不重训；同样要求最终产物、完整折指标和文件摘要。
    finalized = metrics.get("final_retraining_performed") or (
        spec["estimator"] in ("sonnenwald_2019", "etminan_2017", "liu_wang_2024")
        and metrics.get("final_parameter_snapshot_saved")
    )
    if not finalized or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        return {}
    if metrics.get("split_mode") != spec["split_mode"] or len(metrics.get("folds", [])) != expected["cross_validation"]["n_splits"]:
        return {}
    if resolved.get("model") != expected["model"] or resolved.get("seed") != expected["seed"]:
        return {}
    if resolved.get("cross_validation") != expected["cross_validation"] or resolved.get("data") != expected["data"]:
        return {}
    if resolved.get("training") != expected["training"] or resolved.get("output") != expected["output"] or resolved.get("mode") != "cv":
        return {}
    if resolved.get("estimator") != spec["estimator"]:
        return {}
    if spec["estimator"] != TRANSFORMER_ESTIMATOR:
        if resolved.get("baselines") != expected["baselines"] or metrics.get("estimator") != spec["estimator"]:
            return {}
        checkpoint_stat = checkpoint.stat()
        if metrics.get("final_model_size_bytes") != checkpoint_stat.st_size:
            return {}
        if metrics.get("final_model_sha256") != _checkpoint_digest(
            str(checkpoint.resolve()), checkpoint_stat.st_mtime_ns, checkpoint_stat.st_size,
        ):
            return {}
    aggregate = metrics.get("aggregate", {})
    if not isinstance(aggregate, dict) or not all(key in aggregate for key in ("MAPE_D", "R2", "MAPE_coverage", "RMSE_D")):
        return {}
    return metrics


def finite_metric(value: object) -> float | None:
    """将合法指标转为 float；NaN、Inf、缺失值显示为空，保留合法的负 R²。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def write_comparison(root: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    """把 plan 中各工况的状态、模型开关和合并测试指标写入 root，并返回明细行。"""
    rows = []
    for spec in plan["cases"]:
        directory = root / spec["case_id"]
        state = read_json(directory / STATE_NAME)
        metrics = completed_metrics(root, plan, spec)
        status = state.get("status", "prepared")
        if status == "completed" and not metrics:
            status = "incomplete"
        aggregate = metrics.get("aggregate", {})
        # 历史 Transformer 工况的三项开关均为关闭；传统基线的对应列留空。
        modern_switches = {
            key: spec.get(key, default) if spec["estimator"] == TRANSFORMER_ESTIMATOR else None
            for key, default in MODERN_COMPONENT_DEFAULTS.items()
        }
        rows.append({**spec, **modern_switches, "shared_coefficient": spec.get("shared_coefficient", False), "status": status,
                      **{key: finite_metric(aggregate.get(key)) for key in ("MAPE_D", "R2", "MAPE_coverage", "MAE_D", "RMSE_D", "sMAPE_D")},
                     "best_MAPE_D_in_split": False, "best_R2_in_split": False,
                     "fold_count": len(metrics["folds"]) if metrics else None,
                     "elapsed_seconds": state.get("elapsed_seconds"), "exit_code": state.get("exit_code"),
                     "artifacts_dir": str(directory / ARTIFACTS_NAME), "log_path": str(directory / LOG_NAME),
                     "error": state.get("error", "")})

    # 仅在同种划分内部标注最优值；两种划分衡量的泛化任务不同，不合并排名。
    for split in dict.fromkeys(row["split_mode"] for row in rows):
        for metric, choose in (("MAPE_D", min), ("R2", max)):
            available = [row for row in rows if row["split_mode"] == split and row["status"] == "completed" and row[metric] is not None]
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

    # MAPE_D 已是百分数，不再次乘 100；缺失或无定义指标显示为“—”。
    modern = plan.get("suite") == MODERN_ABLATION_SUITE
    title = "Transformer 新组件消融" if modern else "Transformer 与 baseline 比较"
    description = (
        "sample 随机划分单条样本，plant_count 按株数分组。包含原有工况及七种新增组件组合。"
        if modern else
        "sample 随机划分单条样本，plant_count 按株数分组。四种学习baseline及三种刚性圆柱公式预测总力。"
    )
    lines = [f"# {len(rows)} 工况 {title}", "", "MAPE_D 单位为 %，越小越好；R² 越大越好。指标取 cv_metrics.json 的 aggregate。",
             description,
             "predict_coefficient=True 为系数乘传统单株力。所有工况共用公共划分和训练镜像设置。",
             "空白指标表示尚未完整训练成功，或该指标无数学定义；每个工况独立完成交叉验证与全量重训。", "",
             f"数据：{plan['base_config']['data']['dataset_path']}；样本 {plan['dataset_sample_count']}；"
             f"seed={plan['base_config']['seed']}；折数={plan['base_config']['cross_validation']['n_splits']}。", "",
               "| 划分 | 算法 | RoPE | relative value | predict_coefficient | 共享系数 | Gated Attention | QUEST | Derf | 状态 | MAPE_D (%) ↓ | RMSE_D (N) ↓ | R² ↑ | 产物 |",
               "|---|---|---|---|---|---|---|---|---|---|---:|---:|---:|---|"]
    for row in rows:
        mape = "—" if row["MAPE_D"] is None else f"{row['MAPE_D']:.6f}"
        r2 = "—" if row["R2"] is None else f"{row['R2']:.6f}"
        if row["best_MAPE_D_in_split"]:
            mape = f"**{mape}**"
        if row["best_R2_in_split"]:
            r2 = f"**{r2}**"
        rope = "—" if row["use_rope"] is None else str(row["use_rope"])
        relative = "—" if row["use_relative_value"] is None else str(row["use_relative_value"])
        rmse = "—" if row["RMSE_D"] is None else f"{row['RMSE_D']:.6f}"
        switches = " | ".join("—" if row[key] is None else str(row[key]) for key in MODERN_COMPONENT_DEFAULTS)
        lines.append(f"| {row['split_mode']} | {row['estimator']} | {rope} | {relative} | {row['predict_coefficient']} | "
                     f"{row['shared_coefficient']} | {switches} | {row['status']} | "
                     f"{mape} | {rmse} | {r2} | [artifacts]({row['case_id']}/{ARTIFACTS_NAME}/) |")
    markdown = root / "comparison.md"
    temporary = markdown.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(markdown)
    # 根目录保留原有比较表入口，同时在批次 artifacts 中提供可集中查看的同一份结果。
    comparison_dir = root / ARTIFACTS_NAME
    comparison_dir.mkdir(exist_ok=True)
    (comparison_dir / "comparison.csv").write_bytes(csv_path.read_bytes())
    # 镜像表的链接需要先返回批次根目录，再进入各工况 artifacts。
    (comparison_dir / "comparison.md").write_text("\n".join(lines).replace(
        "](", "](../"), encoding="utf-8")
    return rows


def comparison_case_label(row: dict[str, Any]) -> str:
    """由 row 的模型设置生成两种划分共用的工况名称。"""
    if row["estimator"] != TRANSFORMER_ESTIMATOR:
        return row["estimator"]
    if row.get("shared_coefficient"):
        return "流速与角度共享系数"
    if any(row.get(key) for key in MODERN_COMPONENT_DEFAULTS):
        return "Transformer + " + " + ".join(label for key, label in MODERN_COMPONENT_LABELS.items() if row.get(key))
    rope = "开" if row["use_rope"] else "关"
    relative = "开" if row["use_relative_value"] else "关"
    output = "系数" if row["predict_coefficient"] else "直接力"
    return f"Transformer（RoPE {rope}，相对几何 {relative}，{output}）"


def write_comparison_plots(root: Path, rows: list[dict[str, Any]], suite: str = DEFAULT_ABLATION_SUITE) -> None:
    """为 root/artifacts 绘制每项指标的双向柱状图。

    rows 提供完成状态和指标，suite 提供实验组名称。同一配置左右对齐，左边为
    sample，右边为 plant_count。负指标使用共同的较低基准，刻度和柱端仍显示
    原始带符号数值；缺少一侧结果时显示空缺标记。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    destination = root / ARTIFACTS_NAME
    destination.mkdir(exist_ok=True)
    paired = {}
    for row in rows:
        if row["status"] != "completed" or row["split_mode"] not in SPLIT_MODES:
            continue
        # 使用配置而非目录名配对，保证原有工况和新组件组合都能正确对齐。
        identity = (
            row["estimator"], row["use_rope"], row["use_relative_value"], row["predict_coefficient"],
            bool(row.get("shared_coefficient")), *(bool(row.get(key)) for key in MODERN_COMPONENT_DEFAULTS),
        )
        paired.setdefault(identity, {})[row["split_mode"]] = row

    font_settings = {"font.sans-serif": list(COMPARISON_FONT_FAMILIES), "axes.unicode_minus": False}
    written = False
    with plt.rc_context(font_settings):
        for metric, title in COMPARISON_METRICS:
            available = [
                pair for pair in paired.values()
                if any(finite_metric(row.get(metric)) is not None for row in pair.values())
            ]
            if not available:
                continue
            values = [
                finite_metric(row.get(metric)) for pair in available for row in pair.values()
                if finite_metric(row.get(metric)) is not None
            ]
            minimum, maximum = min(values), max(values)
            # 负 R² 也必须画在所属分组的一侧，因此两翼采用同一个较低基准。
            # 横轴将偏移距离还原为真实指标值，防止把负值误画成正值。
            baseline = 0.0
            if minimum < baseline:
                baseline = minimum - max(maximum - minimum, abs(minimum)) * COMPARISON_NEGATIVE_MARGIN
            span = maximum - baseline or 1.0
            height = max(COMPARISON_FIGURE_SIZE[1], len(available) * COMPARISON_ROW_HEIGHT + COMPARISON_VERTICAL_PADDING)
            figure, axis = plt.subplots(figsize=(COMPARISON_FIGURE_SIZE[0], height))
            try:
                for split, direction in (("sample", -1), ("plant_count", 1)):
                    for index, pair in enumerate(available):
                        value = finite_metric(pair.get(split, {}).get(metric))
                        # 某个工况缺结果时保留其行位置，避免两侧配置错位。
                        if value is None:
                            axis.text(direction * span * COMPARISON_LABEL_OFFSET, index, "—",
                                      ha="right" if direction < 0 else "left", va="center")
                            continue
                        endpoint = direction * (value - baseline)
                        axis.barh(index, endpoint, height=COMPARISON_BAR_HEIGHT,
                                  color=COMPARISON_COLORS[split])
                        axis.annotate(
                            f"{value:.4g}", xy=(endpoint, index),
                            xytext=(direction * COMPARISON_VALUE_OFFSET_POINTS, 0), textcoords="offset points",
                            ha="right" if direction < 0 else "left", va="center", fontsize=COMPARISON_VALUE_FONT_SIZE,
                        )

                ticks = [span * index / COMPARISON_TICKS_PER_SIDE for index in range(COMPARISON_TICKS_PER_SIDE + 1)]
                positions = [-value for value in reversed(ticks[1:])] + ticks
                axis.set_xticks(positions, labels=[f"{baseline + abs(value):.3g}" for value in positions])
                axis.set_xlim(-span * COMPARISON_SIDE_PADDING, span * COMPARISON_SIDE_PADDING)
                axis.set_yticks(range(len(available)), labels=[comparison_case_label(next(iter(pair.values()))) for pair in available])
                axis.invert_yaxis()
                axis.axvline(0.0, color="black", linewidth=1.1)
                if baseline < 0:
                    # 虚线标出真正的零值，便于阅读负 R² 与正 R² 的分界。
                    for position in (baseline, -baseline):
                        axis.axvline(position, color="grey", linestyle="--", linewidth=0.8)
                axis.set_title(f"{suite} · {title}", pad=COMPARISON_TITLE_PADDING)
                axis.set_xlabel(f"两侧使用相同刻度；中轴对应 {baseline:.3g}，柱端标注实际数值")
                axis.grid(axis="x", alpha=0.2)
                axis.set_axisbelow(True)
                axis.spines[["top", "right", "left"]].set_visible(False)
                legend_handles = [
                    Patch(facecolor=COMPARISON_COLORS[split], label=f"{split}（{'左' if split == 'sample' else '右'}）")
                    for split in SPLIT_MODES
                ]
                axis.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False)
                figure.tight_layout()
                image_path = destination / f"comparison_{metric}.png"
                temporary = image_path.with_suffix(".png.tmp")
                figure.savefig(temporary, format="png", dpi=COMPARISON_DPI)
                temporary.replace(image_path)
                written = True
            finally:
                plt.close(figure)
    if written:
        # 移除已被新格式取代的两个旧汇总图，避免 artifacts 中出现过时对比图。
        for split in SPLIT_MODES:
            (destination / f"comparison_{split}.png").unlink(missing_ok=True)


def training_command(python: Path, root: Path, spec: dict[str, Any]) -> list[str]:
    """返回该工况的参数列表；python 指解释器，root 指批次目录，路径含空格也无需 shell 引号。"""
    directory = root / spec["case_id"]
    is_transformer = spec["estimator"] == TRANSFORMER_ESTIMATOR
    command = [str(python.resolve()), "-u", "-m", "model.train" if is_transformer else "model.train_baseline",
               "--mode", "cv", "--config", str(directory / CONFIG_NAME), "--artifact-dir", str(directory / ARTIFACTS_NAME)]
    if not is_transformer:
        command.extend(("--estimator", spec["estimator"]))
    return command


def execute_training(command: list[str], log_path: Path, quiet: bool) -> int:
    """串行启动 command，追加 UTF-8 日志到 log_path；quiet 仅关闭终端逐行回显。"""
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    with log_path.open("a", encoding="utf-8", newline="") as log:
        log.write(f"\n===== {timestamp()} 新的一次完整训练尝试 =====\n")
        log.write(subprocess.list2cmdline(command) + "\n")
        log.flush()
        process = subprocess.Popen(command, cwd=REPO_ROOT, shell=False, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if not quiet:
                    print(line, end="", flush=True)
            return process.wait()
        finally:
            # Ctrl+C 时停止当前子进程，保留已完成的其他工况，避免后台继续占用 GPU。
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=CHILD_STOP_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()


def run_cases(root: Path, plan: dict[str, Any], arguments: argparse.Namespace) -> int:
    """按计划逐个训练；默认跳过已完成工况，失败继续，返回 0 或失败退出码 1。"""
    failed = False
    # 数量从实际计划获取，新增实验不再需要同步修改多处写死的进度分母。
    case_count = len(plan["cases"])
    for number, spec in enumerate(plan["cases"], start=1):
        directory = root / spec["case_id"]
        if not arguments.rerun_completed and completed_metrics(root, plan, spec):
            print(f"[{number}/{case_count}] 跳过已完成：{spec['case_id']}", flush=True)
            continue
        if read_json(root / SHARED_SPLITS_NAME) != plan["shared_splits"]:
            raise ValueError("批次执行期间公共划分清单发生改变，已停止。")
        # 每次训练前复核输入身份。用户中途编辑训练代码或数据时，不混合不同版本。
        for path, expected_hash in plan["input_sha256"].items():
            if sha256(Path(path)) != expected_hash:
                raise ValueError(f"批次执行期间输入发生改变，已停止：{path}")
        previous = read_json(directory / STATE_NAME)
        state = {"case_id": spec["case_id"], "status": "running", "started_at": timestamp(),
                 "attempt": previous.get("attempt", 0) + 1,
                 "config_fingerprint": fingerprint(case_config(plan, spec, root))}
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
            state.update(finished_at=timestamp(), elapsed_seconds=round(time.monotonic() - started, ELAPSED_DECIMALS))
            write_json(directory / STATE_NAME, state)
            write_comparison(root, plan)
        print(f"[{number}/{case_count}] {state['status']}：{spec['case_id']}", flush=True)
        if state["status"] == "failed" and arguments.fail_fast:
            break
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    """创建 CLI；默认准备/运行完整消融矩阵，参数可统一覆盖基准训练设置。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="所有工况共有的基准 YAML")
    parser.add_argument("--suite", choices=tuple(DEFAULT_OUTPUT_ROOTS), default=DEFAULT_ABLATION_SUITE,
                        help="legacy 为原有对照，modern 为 Gated Attention、QUEST 与 Derf 全组合")
    parser.add_argument("--output-dir", type=Path, default=None, help="独立批次目录，缺省按 --suite 选择")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON, help="启动训练所用 Python；默认当前解释器")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="统一覆盖全部工况的数据集；省略沿用 YAML")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="统一覆盖 device，例如 cuda/cpu/auto")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS, help="统一覆盖最大 epoch 数")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="统一覆盖 batch size")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="全部工况共用的随机种子")
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS, help="统一覆盖交叉验证折数")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=DEFAULT_DRY_RUN, help="只生成全部配置和待运行比较表，不训练")
    mode.add_argument("--summarize-only", action="store_true", default=DEFAULT_SUMMARIZE_ONLY, help="只从已有批次重建比较表，不训练")
    parser.add_argument("--fail-fast", action="store_true", default=DEFAULT_FAIL_FAST, help="一个工况失败后立即停止；默认继续其他工况")
    parser.add_argument("--quiet", action="store_true", default=DEFAULT_QUIET, help="只显示批次进度，完整训练日志仍写文件")
    parser.add_argument("--rerun-completed", action="store_true", default=DEFAULT_RERUN_COMPLETED,
                        help="完整重训已完成工况；训练入口会清理对应 artifacts，请谨慎使用")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 入口；argv 为参数列表，None 表示读取命令行。不会自动启动额外后台任务。"""
    arguments = build_parser().parse_args(argv)
    root = (arguments.output_dir or DEFAULT_OUTPUT_ROOTS[arguments.suite]).expanduser().resolve()
    try:
        if arguments.summarize_only and not (root / MANIFEST_NAME).is_file():
            raise FileNotFoundError("批次不存在，不能仅汇总；请先生成计划或开始运行。")
        validate_output_root(root)
        with batch_lock(root):
            if arguments.summarize_only:
                plan = read_json(root / MANIFEST_NAME)
                suite = plan.get("suite", DEFAULT_ABLATION_SUITE)
                if plan.get("cases") != case_specs(suite):
                    raise ValueError("批次工况定义与当前消融矩阵不一致；请使用新的 --output-dir。")
                rows = write_comparison(root, plan)
                if plan["base_config"]["baselines"]["write_plots"]:
                    write_comparison_plots(root, rows, suite)
                print(f"已更新比较表：{root / 'comparison.csv'}")
                return 0
            plan = prepare_batch(root, build_plan(arguments))
            write_comparison(root, plan)
            print(f"批次目录：{root}\n样本：{plan['dataset_sample_count']}；{len(plan['cases'])} 工况；每工况 {plan['base_config']['cross_validation']['n_splits']} 折及一次全量重训。", flush=True)
            if arguments.dry_run:
                for spec in plan["cases"]:
                    print(subprocess.list2cmdline(training_command(arguments.python, root, spec)))
                print("仅生成计划和配置，未启动训练；comparison.csv 的指标待训练后自动填写。")
                return 0
            code = run_cases(root, plan, arguments)
            rows = write_comparison(root, plan)
            if plan["base_config"]["baselines"]["write_plots"]:
                write_comparison_plots(root, rows, arguments.suite)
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
