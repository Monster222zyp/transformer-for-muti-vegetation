"""MLP、Ridge、SVR、Random Forest 的固定格点特征、总力预测与保存恢复工具。"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch.utils.data import Subset

from .hydro.data import HydroDataset, MirrorTrainingDataset
from .hydro.geometry import POINT_COUNT, build_hex_coordinates
from .training.metrics import compute_metrics_by_flow_speed, compute_regression_metrics
from .training.visualization import (
    write_drag_comparison_by_flow_speed_plot,
    write_drag_comparison_plot,
    write_drag_parity_plots,
)


# 所有格式、容差及固定特征定义集中在顶部；模型超参数默认值见 training/config.py。
BASELINE_NAMES = ("mlp", "ridge", "svr", "random_forest")
BASELINE_BUNDLE_VERSION = 1
FEATURE_SCHEMA_VERSION = 1
PLANT_FEATURE_NAMES = ("occupied", "x", "y", "angle_sin", "angle_cos", "log_relative_ei")
FEATURE_COUNT = POINT_COUNT * len(PLANT_FEATURE_NAMES) + 1
GRID_ROTATION_STEP_DEGREES = 60.0
GRID_MATCH_TOLERANCE = 2.0e-5  # 单位格距；允许 float32 坐标转换产生的舍入误差。
EMPTY_FEATURE_VALUE = 0.0
DEFAULT_PREDICTION_PREFIX = "evaluation"
JSON_INDENT = 2
JOBLIB_COMPRESSION = 3
MODEL_OBJECTIVES = {
    "mlp": "squared_error_with_l2", "ridge": "squared_error_with_l2",
    "svr": "epsilon_insensitive", "random_forest": "squared_error",
}


def _as_numpy(value: Any) -> np.ndarray:
    """value 可为 CPU/GPU Tensor 或数组；返回 float64 数组，不改变原对象。"""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def feature_schema(config: dict[str, Any]) -> dict[str, Any]:
    """config 提供逐株 EI 参考量；返回可随模型保存的列名、单位及编码版本。"""

    reference = float(config["model"]["stiffness_reference_nm2"])
    if not math.isfinite(reference) or reference <= 0.0:
        raise ValueError("baseline 的 stiffness_reference_nm2 必须为有限正数。")
    return {
        "version": FEATURE_SCHEMA_VERSION, "feature_count": FEATURE_COUNT,
        "stiffness_reference_nm2": reference, "position_unit": "grid_spacing",
        "target_unit": "N",
        "feature_names": [f"grid_{slot:02d}_{name}" for slot in range(POINT_COUNT)
                          for name in PLANT_FEATURE_NAMES] + ["flow_speed"],
    }


def encode_sample(sample: dict[str, Any], schema: dict[str, Any]) -> np.ndarray:
    """把 sample 编码为 223 列；schema 提供训练时固定的 EI 参考量和编码版本。

    原始及镜像样本都根据实际坐标恢复 37 个规范格点。不能依赖镜像后 layout 的
    置位顺序，因为镜像包装器会重新排序植物；小数角镜像还涉及规范点阵的旋转。
    返回一维 float64 数组，空槽全部为零，最后一列为真实流速 m/s。
    """

    if schema.get("version") != FEATURE_SCHEMA_VERSION or schema.get("feature_count") != FEATURE_COUNT:
        raise ValueError("不支持的 baseline 特征编码版本或维度。")
    positions = _as_numpy(sample["positions"])
    angles = _as_numpy(sample["plant_angles"])
    stiffness = _as_numpy(sample["plant_stiffness"])
    mask = np.asarray(_as_numpy(sample["plant_mask"]), dtype=bool)
    count = len(positions)
    if positions.shape != (count, 2) or any(value.shape != (count,) for value in (angles, stiffness, mask)):
        raise ValueError("baseline 的逐株位置、角度、EI 和 mask 必须对齐。")
    positions, angles, stiffness = positions[mask], angles[mask], stiffness[mask]
    if not 0 < len(positions) <= POINT_COUNT:
        raise ValueError("baseline 的真实植株数量必须在 1～37 之间。")
    if not all(np.isfinite(value).all() for value in (positions, angles, stiffness)) or np.any(stiffness <= 0.0):
        raise ValueError("baseline 逐株输入必须有限，且 EI 必须大于零。")

    # schema1 使用固定格点；schema2/3 的实际坐标由规范点阵按 angle%60 顺时针旋转。
    residual = float(sample["angle"]) % GRID_ROTATION_STEP_DEGREES if int(sample["schema_version"]) >= 2 else 0.0
    radians = np.deg2rad(residual)
    cosine, sine = np.cos(radians), np.sin(radians)
    canonical = np.column_stack((positions[:, 0] * cosine - positions[:, 1] * sine,
                                 positions[:, 0] * sine + positions[:, 1] * cosine))
    reference_positions = np.asarray(build_hex_coordinates(), dtype=np.float64)
    distances = np.linalg.norm(canonical[:, None, :] - reference_positions[None, :, :], axis=-1)
    slots = distances.argmin(axis=1)
    if np.any(distances[np.arange(len(slots)), slots] > GRID_MATCH_TOLERANCE):
        raise ValueError("baseline 无法把实际坐标映射回 37 个规范格点。")
    if len(set(slots.tolist())) != len(slots):
        raise ValueError("baseline 同一格点不能放入多株水草。")

    # 每株使用同一个槽位映射填写全部属性，真实连续坐标仍进入模型，避免丢失旋转几何。
    features = np.full((POINT_COUNT, len(PLANT_FEATURE_NAMES)), EMPTY_FEATURE_VALUE, dtype=np.float64)
    plant_radians = np.deg2rad(angles)
    features[slots] = np.column_stack((
        np.ones(len(slots)), positions, np.sin(plant_radians), np.cos(plant_radians),
        np.log(stiffness / float(schema["stiffness_reference_nm2"])),
    ))
    encoded = np.concatenate((features.reshape(-1), [float(sample["flow_speed"])]))
    if not np.isfinite(encoded).all():
        raise ValueError("baseline 编码包含非有限数值。")
    return encoded


def encode_dataset(dataset: HydroDataset, schema: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """dataset 为原始未增强样本，schema 固定列定义；返回 X[样本数,223]、y[样本数]。"""

    features = np.stack([encode_sample(dataset[index], schema) for index in range(len(dataset))])
    targets = np.asarray([float(dataset[index]["target_drag"]) for index in range(len(dataset))], dtype=np.float64)
    return features, targets


def training_arrays(
    dataset: HydroDataset, features: np.ndarray, targets: np.ndarray, indices: Sequence[int],
    schema: dict[str, Any], mirror_augmentation: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """按 indices 提取 train；仅在 mirror_augmentation 为真时为这些训练样本追加镜像。

    features/targets 为完整原始数据，schema 决定镜像后的格点编码。验证与测试不经过
    此函数，因此不会因增强跨集合泄漏，也不会读取它们的标准化统计。
    """

    indices = np.asarray(indices, dtype=np.int64)
    if not mirror_augmentation:
        return features[indices], targets[indices]
    augmented = MirrorTrainingDataset(Subset(dataset, indices.tolist()))
    mirrored = [encode_sample(augmented[len(indices) + index], schema) for index in range(len(indices))]
    return np.vstack((features[indices], np.stack(mirrored))), np.concatenate((targets[indices], targets[indices]))


def create_regressor(estimator: str, config: dict[str, Any], seed: int) -> Any:
    """estimator 选择四种算法；config 提供超参数；seed 与 Transformer 一样按 fold 偏移。

    MLP/Ridge/SVR 的输入缩放器封装在 Pipeline 中；目标缩放封装在
    TransformedTargetRegressor 中，fit 仅使用 train，predict 自动恢复 N 单位。
    """

    if estimator not in BASELINE_NAMES:
        raise ValueError(f"未知 baseline：{estimator!r}。")
    options = copy.deepcopy(config["baselines"][estimator])
    scale_target = options.pop("standardize_target")
    if not isinstance(scale_target, bool):
        raise ValueError("standardize_target 必须是布尔值。")
    if estimator == "mlp":
        if options.get("early_stopping") is not False:
            raise ValueError("baseline MLP 必须关闭内部 early_stopping，使用项目既有划分。")
        options["hidden_layer_sizes"] = tuple(options["hidden_layer_sizes"])
        # 批次 --max-epochs 也能限制 MLP 的迭代预算，方便所有模型一起做短运行验证。
        options["max_iter"] = min(int(options["max_iter"]), int(config["training"]["max_epochs"]))
        model = MLPRegressor(random_state=seed, **options)
    elif estimator == "ridge":
        model = Ridge(random_state=seed, **options)
    elif estimator == "svr":
        model = SVR(**options)
    else:
        model = RandomForestRegressor(random_state=seed, **options)
    steps = [] if estimator == "random_forest" else [("scaler", StandardScaler())]
    pipeline = Pipeline([*steps, ("regressor", model)])
    return TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler()) if scale_target else pipeline


def make_bundle(
    regressor: Any, estimator: str, config: dict[str, Any], schema: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """把已拟合 regressor、算法名、配置、特征 schema 和评估 metadata 组成恢复文件。"""

    return {
        "bundle_version": BASELINE_BUNDLE_VERSION, "estimator": estimator, "regressor": regressor,
        "config": copy.deepcopy(config), "feature_schema": schema, "checkpoint_metadata": metadata,
        "versions": {"scikit_learn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
    }


def save_bundle(path: str | Path, bundle: dict[str, Any]) -> None:
    """path 为 .joblib 输出路径，bundle 保存完整训练管线；先写临时文件再原子替换。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    joblib.dump(bundle, temporary, compress=JOBLIB_COMPRESSION)
    temporary.replace(destination)


def load_bundle(path: str | Path) -> dict[str, Any]:
    """从 path 恢复 baseline，核对版本与特征定义；返回可直接预测的完整字典。"""

    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict) or bundle.get("bundle_version") != BASELINE_BUNDLE_VERSION:
        raise ValueError("不支持的 baseline 模型文件。")
    if bundle.get("estimator") not in BASELINE_NAMES or not callable(getattr(bundle.get("regressor"), "predict", None)):
        raise ValueError("baseline 模型缺少有效的算法或预测管线。")
    if bundle.get("feature_schema") != feature_schema(bundle["config"]):
        raise ValueError("baseline 模型的特征顺序、版本或 EI 参考量不匹配。")
    return bundle


def predict_rows(
    bundle: dict[str, Any], dataset: HydroDataset, features: np.ndarray, indices: Sequence[int],
) -> list[dict[str, Any]]:
    """bundle 为已拟合模型，features 为相同 schema 的输入；按 indices 导出 N 单位总力。

    baseline 没有逐株输出，不能制造 plant_drag 或 latent coefficient；物理基准字段
    为 None，供现有总力绘图与指标函数识别“无传统物理基准”的模式。
    """

    indices = np.asarray(indices, dtype=np.int64)
    predicted = np.asarray(bundle["regressor"].predict(features[indices]), dtype=np.float64).reshape(-1)
    if predicted.shape != indices.shape or not np.isfinite(predicted).all():
        raise ValueError("baseline 的总力预测形状不匹配或包含非有限数值。")
    predicted = np.maximum(predicted, float(bundle["config"]["baselines"]["clip_prediction_min"]))
    rows = []
    for index, value in zip(indices, predicted):
        sample = dataset[int(index)]
        rows.append({
            "source_index": int(sample["source_index"]), "sample_id": str(sample["sample_id"]),
            "model_id": int(sample["model_id"]), "angle": float(sample["angle"]),
            "flow_speed": round(float(sample["flow_speed"]), 1), "plant_count": len(sample["positions"]),
            "raw_target_drag": float(sample["raw_target_drag"]), "target_drag": float(sample["target_drag"]),
            "predicted_drag": float(value), "estimator": bundle["estimator"], "predict_coefficient": False,
            "isolated_drag": None, "target_C": None, "predicted_C": None,
        })
    return rows


def metrics_for_rows(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """rows 是非空逐样本总力预测；按现有训练口径计算总力指标，C 指标为 NaN。"""

    return compute_regression_metrics([row["target_drag"] for row in rows],
                                      [row["predicted_drag"] for row in rows], isolated_drag=None)


def write_json(path: str | Path, payload: Any) -> None:
    """path 为 JSON 位置，payload 为指标/配置；沿用项目 NaN 表示无定义指标的规则。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=JSON_INDENT, allow_nan=True), encoding="utf-8")


def write_rows(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    """把非空 rows 以 UTF-8 BOM 写到 path，列顺序由首行决定，None 写为空单元格。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_prediction_artifacts(
    output_dir: str | Path, prefix: str, rows: Sequence[dict[str, Any]], config: dict[str, Any],
) -> dict[str, float]:
    """output_dir/prefix 指产物位置，rows 是预测，config 控制绘图；返回总体指标。

    复用 Transformer 的总力指标与图形口径，但不输出不存在的逐株力或系数文件。
    """

    output_dir = Path(output_dir)
    metrics = metrics_for_rows(rows)
    write_rows(output_dir / f"{prefix}_predictions.csv", rows)
    write_json(output_dir / f"{prefix}_metrics.json", metrics)
    write_json(output_dir / f"{prefix}_metrics_by_flow_speed.json", compute_metrics_by_flow_speed(rows))
    if config["baselines"]["write_plots"]:
        write_drag_comparison_plot(rows, output_dir / f"{prefix}_drag_comparison.png")
        write_drag_comparison_by_flow_speed_plot(rows, output_dir / f"{prefix}_drag_comparison_by_flow_speed.png")
        write_drag_parity_plots(rows, output_dir, prefix=prefix,
                                axis_mode=config["output"]["drag_parity_axis_mode"])
    return metrics
