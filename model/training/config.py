"""YAML 配置读取、默认值补全与快照工具。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from ..models.model import DEFAULT_SHARED_COEFFICIENT, MODERN_COMPONENT_DEFAULTS
from ..hydro.rigid_cylinder_baselines import DEFAULT_RIGID_CONFIG, RIGID_BASELINE_NAMES


DEFAULT_TRAINING_MIRROR_AUGMENTATION = True
# 散点图默认独立取范围；shared 用于需要两图严格共用尺度的展示。
DEFAULT_DRAG_PARITY_AXIS_MODE = "independent"
DRAG_PARITY_AXIS_MODES = ("independent", "shared")
DEFAULT_PREDICT_COEFFICIENT = True  # 缺省与旧配置一致，预测 c 后乘传统单株力。
# 四种 baseline 的默认参数集中在这里；base.yaml 可以逐项覆盖，不影响 Transformer 配置。
DEFAULT_BASELINE_CONFIG: dict[str, Any] = {
    "write_plots": True,
    "clip_prediction_min": 0.0,
    # 三种固定公式共享有单位的参数；深复制防止配置之间相互污染。
    "rigid_cylinders": copy.deepcopy(DEFAULT_RIGID_CONFIG),
    **{name: {"standardize_target": False} for name in RIGID_BASELINE_NAMES},
    "mlp": {
        "hidden_layer_sizes": [64, 32], "activation": "relu", "solver": "adam",
        "alpha": 1.0e-4, "batch_size": 32, "learning_rate_init": 1.0e-3,
        "max_iter": 300, "tol": 1.0e-4, "n_iter_no_change": 20,
        # 禁止 sklearn 在 train 内再次随机切出验证集；沿用项目外部 validation。
        "early_stopping": False, "standardize_target": True,
    },
    "ridge": {"alpha": 1.0, "solver": "auto", "standardize_target": False},
    "svr": {"kernel": "rbf", "C": 10.0, "epsilon": 0.1, "gamma": "scale", "standardize_target": True},
    "random_forest": {
        "n_estimators": 200, "max_depth": None, "min_samples_leaf": 2,
        "max_features": 1.0, "criterion": "squared_error", "n_jobs": -1,
        "standardize_target": False,
    },
}


DEFAULT_CONFIG: dict[str, Any] = {
    # 训练入口模式：cv 使用自动划分，predefined 使用下方三份独立 JSONL。
    "mode": "cv",
    "seed": 20260814,
    "baselines": DEFAULT_BASELINE_CONFIG,
    "data": {
        "dataset_path": "datasets/towing_291/dataset.jsonl",
        "physics_config_path": "model/configs/physical.yaml",
        "negative_target_policy": "clamp_to_zero",
    },
    "model": {
        "predict_coefficient": DEFAULT_PREDICT_COEFFICIENT,
        "shared_coefficient": DEFAULT_SHARED_COEFFICIENT,
        "global_input_dim": 3,
        "global_hidden_dim": 64,
        "plant_encoder_hidden_dim": 128,
        "stiffness_reference_nm2": 1.0,
        "d_model": 256,
        "n_heads": 8,
        "n_layers": 4,
        "ffn_dim": 1024,
        "dropout": 0.05,
        "use_rope": True,
        "use_relative_value": True,
        "use_conditional_layernorm": True,
        **MODERN_COMPONENT_DEFAULTS,
        "condition_value_on_global": True,
        "condition_relative_value_on_global": True,
        # 正式训练默认使用可微的方向惩罚；HydroTransformer 直接构造时仍默认 none，
        # 保留独立构造的双向 attention 语义；旧 Token checkpoint 仍明确拒绝。
        "directional_attention_mode": "soft",
        "directional_soft_activation": "relu",
        "directional_soft_strength": 1.0,
        "directional_tolerance": 1.0e-6,
    },
    "training": {
        # 用训练集正标签 5% 分位数稳定分母，监督最终总阻力的相对平方误差。
        "loss": "stabilized_relative_mse",
        "relative_loss_floor_strategy": "train_positive_quantile",
        "relative_loss_floor_quantile": 0.05,
        "batch_size": 32,
        # 仅为训练样本追加 y 取负、angle 取负并归一化的镜像，验证和测试不增强。
        "mirror_augmentation": DEFAULT_TRAINING_MIRROR_AUGMENTATION,
        "learning_rate": 3.0e-4,
        "weight_decay": 1.0e-4,
        "max_epochs": 500,
        "early_stopping_patience": 50,
        "gradient_clip": 1.0,
        "num_workers": 0,
        "device": "auto",
        # 每 10 个 epoch 在终端打印一次 train/validation loss。
        "progress_interval_epochs": 10,
        # loss_curve.png 常规采样点间隔；early stop 的最后一点会额外保留。
        "loss_plot_interval_epochs": 10,
        # 完整续训 checkpoint 每 100 个 epoch 保存一次；结束和 early stop 时强制保存。
        "checkpoint_interval_epochs": 100,
    },
    "cross_validation": {
        # 默认保持同一 model_id 完整，避免相近角度和流速跨集合造成数据泄漏。
        "split_mode": "model",
        "n_splits": 5,
        "validation_fraction": 0.2,
    },
    # 三份路径只在 mode=predefined 时使用；None 表示尚未配置。
    "predefined_split": {
        "train_dataset_path": None,
        "validation_dataset_path": None,
        "test_dataset_path": None,
    },
    "output": {
        "artifact_dir": "model/artifacts",
        "drag_parity_axis_mode": DEFAULT_DRAG_PARITY_AXIS_MODE,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并字典；标量和列表由用户配置整体覆盖。"""

    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path | None) -> dict[str, Any]:
    """读取 YAML，并用 :data:`DEFAULT_CONFIG` 补全遗漏字段。"""

    if path is None:
        return copy.deepcopy(DEFAULT_CONFIG)
    with Path(path).open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    if not isinstance(user_config, dict):
        raise ValueError("配置文件顶层必须是键值映射。")
    config = _deep_merge(DEFAULT_CONFIG, user_config)
    # 必须使用 YAML 布尔值，避免字符串 "false" 被 Python 当成开启。
    for key in ("predict_coefficient", "shared_coefficient", *MODERN_COMPONENT_DEFAULTS):
        if not isinstance(config["model"][key], bool):
            raise ValueError(f"model.{key} 必须是布尔值 true 或 false。")
    if not isinstance(config["training"]["mirror_augmentation"], bool):
        raise ValueError("training.mirror_augmentation 必须是布尔值 true 或 false。")
    # 在训练开始和旧产物清理前拒绝未知绘图模式，避免训练结束时才暴露拼写错误。
    if config["output"]["drag_parity_axis_mode"] not in DRAG_PARITY_AXIS_MODES:
        raise ValueError("output.drag_parity_axis_mode 必须是 independent 或 shared。")
    return config


def save_config_snapshot(config: dict[str, Any], path: str | Path) -> None:
    """把实际使用的配置保存为稳定、便于审计的 JSON。"""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
