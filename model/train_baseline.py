"""按项目既有划分训练传统 baseline；支持运行器调用和独立的命令行训练。"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from model.baselines import (
    BASELINE_NAMES, MODEL_OBJECTIVES, create_regressor, encode_dataset, feature_schema,
    make_bundle, metrics_for_rows, predict_rows, save_bundle, training_arrays,
    write_json, write_prediction_artifacts, rigid_model_context,
)
from model.hydro.rigid_cylinder_baselines import RIGID_BASELINE_NAMES
from model.hydro.data import HydroDataset
from model.train import (
    _prepare_cross_validation_splits, _resolve_config_paths, _write_fold_manifest,
)
from model.training.artifacts import prepare_fresh_artifact_directory
from model.training.config import load_config, save_config_snapshot
from model.training.split_manifest import file_sha256


# 运行默认值集中定义。数据、划分、镜像及四模型参数继续由同一份 YAML 控制。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "model" / "configs" / "base.yaml"
DEFAULT_MANAGED_ARTIFACT_ROOT = PROJECT_ROOT / "model" / "artifacts"
DEFAULT_ESTIMATOR = "mlp"
DEFAULT_MODE = "cv"
DEFAULT_ARTIFACT_DIR = None
DEFAULT_MODEL_CHECKPOINT_NAME = "model.joblib"
FINAL_MODEL_CHECKPOINT_NAME = "final_model.joblib"
DEFAULT_FOLD_PREFIX = "fold_"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """argv 为可选命令行列表；返回配置、算法和独立产物目录，供 runner 或终端调用。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="共享训练 YAML")
    parser.add_argument("--estimator", choices=BASELINE_NAMES, default=DEFAULT_ESTIMATOR, help="baseline 算法")
    parser.add_argument("--mode", choices=(DEFAULT_MODE,), default=DEFAULT_MODE, help="使用项目交叉验证协议")
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR, help="覆盖本算法的独立输出目录")
    return parser.parse_args(argv)


def _metadata(
    dataset: HydroDataset, config: dict[str, Any], role: str, test_indices: np.ndarray | None,
    dataset_digest: str,
) -> dict[str, Any]:
    """dataset/config 指定数据协议；role 为 fold/final；test_indices 标记留出测试样本。

    dataset_digest 固定本次 JSONL 内容。metadata 与现有评估范围函数兼容，防止把
    全量重训模型的训练内预测误称为独立测试结果。
    """

    return {
        "checkpoint_role": role, "dataset_path": str(dataset.dataset_path), "dataset_sha256": dataset_digest,
        "negative_target_policy": config["data"]["negative_target_policy"],
        "physical_config": rigid_model_context(config["estimator"], config),
        "split_mode": config["cross_validation"]["split_mode"], "validation_test_overlap": False,
        "evaluation_source_indices": [int(dataset[int(index)]["source_index"]) for index in test_indices]
        if test_indices is not None else None,
        "evaluation_sample_ids": [str(dataset[int(index)]["sample_id"]) for index in test_indices]
        if test_indices is not None else None,
    }


def train_baseline(
    dataset: HydroDataset, config: dict[str, Any], output_dir: Path, prepared_splits: Any,
) -> dict[str, Any]:
    """训练四模型之一并返回汇总；prepared_splits 是已验证的公共分组，output_dir 已安全初始化。

    每折重新创建 sklearn 模型，镜像只进入 train，验证和测试使用原始样本。固定参数
    不根据测试结果选择；普通交叉验证完成后，另行拟合全量模型供外部数据预测。
    """

    estimator = config["estimator"]
    is_rigid = estimator in RIGID_BASELINE_NAMES
    split_mode, splits = prepared_splits
    schema = feature_schema(config)
    features, targets = encode_dataset(dataset, schema)
    write_json(output_dir / "feature_schema.json", schema)
    _write_fold_manifest(output_dir / "fold_assignments.csv", dataset, splits, split_mode)
    digest = file_sha256(dataset.dataset_path)
    # 固定公式没有训练数据需求，也不生成重复镜像来假装增加拟合样本。
    mirrored = config["training"]["mirror_augmentation"] and not is_rigid
    physical_context = rigid_model_context(estimator, config)
    if physical_context is not None:
        write_json(output_dir / "rigid_parameters.json", physical_context)
    all_test_rows = []
    fold_summaries = []

    for split in splits:
        fold_dir = output_dir / f"{DEFAULT_FOLD_PREFIX}{split.fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_x, train_y = training_arrays(dataset, features, targets, split.train_indices, schema, mirrored)
        regressor = create_regressor(estimator, config, int(config["seed"]) + split.fold)
        print(f"{estimator} Fold {split.fold}：train={len(split.train_indices)}，"
              f"增强后={len(train_y)}，validation={len(split.validation_indices)}，test={len(split.test_indices)}", flush=True)
        started = time.monotonic()
        # 学习算法仅拟合本折train；物理算法fit只检查几何，不读取train_y。
        regressor.fit(train_x, train_y)
        training_seconds = time.monotonic() - started
        bundle = make_bundle(regressor, estimator, config, schema,
                             _metadata(dataset, config, "fold", split.test_indices, digest))
        save_bundle(fold_dir / DEFAULT_MODEL_CHECKPOINT_NAME, bundle)

        role_metrics = {}
        for role, indices in (("validation", split.validation_indices), ("test", split.test_indices)):
            rows = predict_rows(bundle, dataset, features, indices)
            for row in rows:
                row.update(fold=split.fold, split_mode=split_mode, split_role=role)
            role_metrics[role] = write_prediction_artifacts(fold_dir, role, rows, config)
            if role == "test":
                all_test_rows.extend(rows)
        fold_summaries.append({
            "fold": split.fold, "estimator": estimator, "train_sample_count": len(split.train_indices),
            "augmented_train_sample_count": len(train_y), "validation_sample_count": len(split.validation_indices),
            "test_sample_count": len(split.test_indices), "training_seconds": training_seconds,
            "validation_metrics": role_metrics["validation"], "test_metrics": role_metrics["test"],
        })
        print(f"{estimator} Fold {split.fold} 完成：test_RMSE_D={role_metrics['test']['RMSE_D']:.6g}", flush=True)

    # 指标使用各折留出测试的合并结果；全量重训产生的预测不加入这些测试指标。
    write_prediction_artifacts(output_dir, "cv", all_test_rows, config)
    summary = {
        "estimator": estimator, "split_mode": split_mode, "validation_test_overlap": False,
        "final_retraining_performed": False, "aggregate": metrics_for_rows(all_test_rows),
        "folds": fold_summaries, "training_objective": MODEL_OBJECTIVES[estimator],
        "target_standardized": config["baselines"][estimator]["standardize_target"],
        "hyperparameter_selection": "fixed_configuration", "mirror_augmentation": mirrored,
        "feature_count": schema["feature_count"],
        "physical_config": physical_context, "label_fitting_performed": not is_rigid,
    }
    write_json(output_dir / "cv_metrics.json", summary)
    all_indices = np.arange(len(dataset), dtype=np.int64)
    train_x, train_y = training_arrays(dataset, features, targets, all_indices, schema, mirrored)
    final_regressor = create_regressor(estimator, config, int(config["seed"]))
    action = "校验全量几何并保存固定参数" if is_rigid else "开始全量拟合"
    print(f"{estimator}：{action}，原始样本={len(dataset)}，增强后={len(train_y)}。", flush=True)
    final_regressor.fit(train_x, train_y)
    final_bundle = make_bundle(final_regressor, estimator, config, schema,
                               _metadata(dataset, config, "final", None, digest))
    save_bundle(output_dir / FINAL_MODEL_CHECKPOINT_NAME, final_bundle)
    # 完成标记附带全量模型的内容摘要，运行器不会把损坏或未完整写入的文件纳入比较。
    summary["final_model_sha256"] = file_sha256(output_dir / FINAL_MODEL_CHECKPOINT_NAME)
    summary["final_model_size_bytes"] = (output_dir / FINAL_MODEL_CHECKPOINT_NAME).stat().st_size
    summary["final_retraining_performed"] = not is_rigid
    summary["final_parameter_snapshot_saved"] = is_rigid
    write_json(output_dir / "cv_metrics.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    """argv 为 CLI 参数列表；先完整检查数据/特征/划分，再初始化并训练独立产物目录。"""

    args = parse_args(argv)
    config = copy.deepcopy(load_config(args.config))
    config["mode"] = DEFAULT_MODE
    config["estimator"] = args.estimator
    config["model"]["predict_coefficient"] = False
    config["resolved_physical_config"] = None
    _resolve_config_paths(config)
    if args.artifact_dir is not None:
        config["output"]["artifact_dir"] = str(args.artifact_dir.expanduser().resolve())
    elif Path(config["output"]["artifact_dir"]) == DEFAULT_MANAGED_ARTIFACT_ROOT / "towing_291" / "transformer":
        # 独立基线按算法保存，避免覆盖同一批次的 Transformer 或其他基线。
        config["output"]["artifact_dir"] = str(DEFAULT_MANAGED_ARTIFACT_ROOT / "towing_291" / "baselines" / args.estimator)
    elif config["output"]["artifact_dir"] == str(DEFAULT_MANAGED_ARTIFACT_ROOT):
        # 独立运行时也不清理整个 Transformer 默认目录，而是使用 baseline 自己的子目录。
        config["output"]["artifact_dir"] = str(DEFAULT_MANAGED_ARTIFACT_ROOT / "baselines" / args.estimator)
    if config["cross_validation"]["split_mode"] not in ("sample", "model", "plant_count"):
        raise ValueError("baseline 入口支持 sample/model/plant_count；固定流速重叠协议不作为独立测试。")
    if not isinstance(config["baselines"]["write_plots"], bool):
        raise ValueError("baselines.write_plots 必须是布尔值。")
    minimum = float(config["baselines"]["clip_prediction_min"])
    if not math.isfinite(minimum) or minimum < 0.0:
        raise ValueError("baselines.clip_prediction_min 必须是有限非负数。")

    dataset = HydroDataset(config["data"]["dataset_path"],
                           negative_target_policy=config["data"]["negative_target_policy"], predict_coefficient=False)
    prepared = _prepare_cross_validation_splits(dataset, config)
    # 在触碰已有训练结果前验证编码和构造参数；几何错误不能导致旧产物被清空。
    checked_features, _ = encode_dataset(dataset, feature_schema(config))
    checked_regressor = create_regressor(args.estimator, config, int(config["seed"]))
    if args.estimator in RIGID_BASELINE_NAMES:
        checked_regressor.predict(checked_features)
    protected = [PROJECT_ROOT, Path.cwd(), Path.home(), Path(args.config).resolve(), dataset.dataset_path]
    if config["cross_validation"].get("split_manifest_path"):
        protected.append(Path(config["cross_validation"]["split_manifest_path"]))
    output_dir = prepare_fresh_artifact_directory(
        config["output"]["artifact_dir"], managed_root=DEFAULT_MANAGED_ARTIFACT_ROOT, protected_paths=protected,
    )
    save_config_snapshot(config, output_dir / "resolved_config.json")
    summary = train_baseline(dataset, config, output_dir, prepared)
    print(f"{args.estimator} 完成：RMSE_D={summary['aggregate']['RMSE_D']:.6g}；产物：{output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
