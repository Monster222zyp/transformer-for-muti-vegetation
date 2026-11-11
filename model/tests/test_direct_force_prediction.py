"""验证直接预测单株力时完整训练、评估和解释流程均不依赖传统求解器。"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import ConcatDataset, Subset

from model import evaluate as evaluate_module
from model import train as train_module
from model.hydro import data as data_module
from model.hydro.data import HydroDataset, MirrorTrainingDataset, collate_hydro_samples
from model.hydro.geometry import POINT_COUNT, build_hex_coordinates
from model.hydro.physics import PhysicalConfig
from model.models import HydroTransformer
from model.training.checkpoint import CHECKPOINT_VERSION, load_checkpoint
from model.training.config import load_config
from model.training.metrics import compute_metrics_by_flow_speed
from model.training.trainer import GlobalFeatureScaler, predict_dataset, write_prediction_result
from model.training.visualization import (
    sort_drag_predictions,
    write_drag_comparison_by_flow_speed_plot,
    write_drag_comparison_plot,
    write_drag_parity_plots,
)
from visualization import plot_plant_coefficients as plotting_module
from visualization import plot_split_drag_comparison as split_plot_module


# 测试使用临时文件和小模型；默认参数集中在顶部，不接触用户现有训练产物。
TEST_SEED = 20261028
TEST_DEVICE = torch.device("cpu")
TEST_FLOW_SPEEDS = (0.1, 0.2, 0.3, 0.4)
TEST_GRID_INDICES = ((0, 18), (18,))
TEST_ANGLE = 0
TEST_STIFFNESS_NM2 = 5.907e-6
TEST_TARGET_N = 0.15
TEST_SCHEMA_VERSION = 3
TEST_MODEL_CONFIG = {
    "d_model": 16, "n_heads": 2, "n_layers": 1, "ffn_dim": 32,
    "dropout": 0.0, "relative_hidden_dim": 8, "coefficient_hidden_dim": 8,
    "global_hidden_dim": 8, "plant_encoder_hidden_dim": 8,
}
TEST_BATCH_SIZE = 2
TEST_LEARNING_RATE = 0.001
TEST_EPOCHS = 1
TEST_HEATMAP_GRID_SIZE = 21
TEST_IMAGE_DPI = 60
TEST_FIGURE_SIZE = (4.0, 4.0)
INVALID_SWITCH_VALUES = ("false", 0, None)
TEST_TRAINING_MODES = ("predefined", "cv")


def _reject_physics(*args: Any, **kwargs: Any) -> None:
    """args/kwargs 接受任意求解接口参数；只要传统物理路径被调用便让测试失败。"""

    raise AssertionError("直接力模式不得读取物理配置或调用传统求解器。")


@pytest.fixture
def forbid_physics(monkeypatch: pytest.MonkeyPatch) -> None:
    """monkeypatch 同时封锁各入口的配置加载及实际单株求解方法，排除缓存掩盖调用。"""

    for module in (data_module, train_module, evaluate_module, plotting_module):
        monkeypatch.setattr(module, "load_physical_config", _reject_physics)
    monkeypatch.setattr(PhysicalConfig, "single_drag_for_angle", _reject_physics)


def _write_dataset(path: Path, prefix: str, speeds: tuple[float, ...]) -> Path:
    """path 为临时 JSONL 路径；prefix 区分集合；speeds 指定每条样本的真实流速。"""

    coordinates = build_hex_coordinates()
    records = []
    for sample_index, speed in enumerate(speeds):
        # 不同样本使用不同株数，使真实 collate 必须处理 padding；零角度采用标准坐标。
        indices = TEST_GRID_INDICES[sample_index % len(TEST_GRID_INDICES)]
        plants = [
            {
                "plant_index": plant_index, "grid_index": grid_index,
                "x": coordinates[grid_index][0], "y": coordinates[grid_index][1],
                "angle": TEST_ANGLE, "stiffness": TEST_STIFFNESS_NM2,
            }
            for plant_index, grid_index in enumerate(indices)
        ]
        records.append({
            "schema_version": TEST_SCHEMA_VERSION, "sample_id": f"{prefix}_{sample_index}",
            "model_id": sample_index + 1, "angle": TEST_ANGLE, "flow_speed": speed,
            "vegetation_layout": "".join("1" if index in indices else "0" for index in range(POINT_COUNT)),
            "plants": plants,
            "measurements": {"TX": 0, "TY": 0, "TZ": 0, "FX_0": TEST_TARGET_N, "FY_0": 0, "FZ": 0},
        })
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


@pytest.fixture
def direct_dataset(tmp_path: Path, forbid_physics: None) -> HydroDataset:
    """返回真实直接力 Dataset；物理路径故意不存在，且所有物理入口已经封锁。"""

    path = _write_dataset(tmp_path / "samples.jsonl", "direct", TEST_FLOW_SPEEDS)
    return HydroDataset(path, predict_coefficient=False, physical_config=tmp_path / "missing.yaml")


def test_direct_force_mask_sum_gradient_and_independence(direct_dataset: HydroDataset) -> None:
    """逐株力必须非负、padding 为零、总力为逐株和，并且与传统力输入完全无关。"""

    torch.manual_seed(TEST_SEED)
    model = HydroTransformer(**TEST_MODEL_CONFIG, predict_coefficient=False)
    batch = collate_hydro_samples([direct_dataset[index] for index in range(TEST_BATCH_SIZE)])
    inputs = {key: batch[key] for key in (
        "positions", "single_drag", "global_features", "plant_mask", "plant_angles", "plant_stiffness",
    )}
    outputs = model(**inputs, return_attention=True)
    assert "coefficient" not in outputs and "log_coefficient" not in outputs
    assert outputs["plant_drag"].shape == batch["plant_mask"].shape
    assert torch.all(outputs["plant_drag"] >= 0)
    assert torch.all(outputs["plant_drag"][~batch["plant_mask"]] == 0)
    torch.testing.assert_close(outputs["total_drag"], outputs["plant_drag"].sum(dim=1))

    # None 或任意旧基准量都不能改变直接预测；NaN 也不能经乘法渗入最终总力。
    for unused_drag in (None, torch.full_like(batch["single_drag"], float("nan"))):
        torch.testing.assert_close(model(**{**inputs, "single_drag": unused_drag})["total_drag"], outputs["total_drag"])

    # 保留真实反向传播和参数更新，确保新激活函数可训练且不会产生非有限梯度。
    optimizer = torch.optim.AdamW(model.parameters(), lr=TEST_LEARNING_RATE)
    initial_bias = model.coefficient_head.output.bias.detach().clone()
    loss = torch.mean((outputs["total_drag"] - batch["target_drag"]) ** 2)
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    optimizer.step()
    assert not torch.equal(initial_bias, model.coefficient_head.output.bias)


def test_nested_mirror_never_solves_physics(direct_dataset: HydroDataset) -> None:
    """嵌套的 Subset/ConcatDataset 仍应保留 None 物理配置，并在镜像时跳过求解。"""

    assert direct_dataset.physical_config is None
    subset = Subset(ConcatDataset([Subset(direct_dataset, [0]), Subset(direct_dataset, [1])]), [1, 0])
    augmented = MirrorTrainingDataset(subset)
    for index in range(len(subset)):
        original = augmented[index]
        mirrored = augmented[index + len(subset)]
        assert torch.all(mirrored["single_drag"] == 0)
        assert mirrored["target_drag"] == original["target_drag"]
        assert sorted(mirrored["plant_stiffness"].tolist()) == sorted(original["plant_stiffness"].tolist())


def test_direct_predictions_metrics_and_plots(direct_dataset: HydroDataset, tmp_path: Path) -> None:
    """导出真实含义的逐株 N 单位预测，缺少基准时总力指标和所有总力图仍可生成。"""

    model = HydroTransformer(**TEST_MODEL_CONFIG, predict_coefficient=False)
    indices = np.arange(len(direct_dataset))
    scaler = GlobalFeatureScaler.fit(direct_dataset, indices)
    result = predict_dataset(model, direct_dataset, indices, collate_hydro_samples,
                             TEST_BATCH_SIZE, 0, scaler, TEST_DEVICE)
    assert math.isfinite(result.metrics["RMSE_D"])
    assert math.isnan(result.metrics["RMSE_C"])
    for row in result.predictions:
        assert row["isolated_drag"] is row["target_C"] is row["predicted_C"] is None
        plant_rows = [plant for plant in result.plant_coefficients if plant["sample_id"] == row["sample_id"]]
        assert sum(plant["predicted_plant_drag"] for plant in plant_rows) == pytest.approx(row["predicted_drag"])
        assert all(plant["latent_coefficient"] is plant["single_drag"] is None for plant in plant_rows)
    assert all(math.isnan(metrics["MAE_C"]) for metrics in compute_metrics_by_flow_speed(result.predictions).values())

    write_prediction_result(result, tmp_path, "direct")
    assert (tmp_path / "direct_plant_forces.csv").is_file()
    assert not (tmp_path / "direct_plant_coefficients.csv").exists()
    # CSV 回读的模式是字符串，空基准列也应被切图脚本正确跳过。
    csv_rows = split_plot_module.read_prediction_csv(tmp_path / "direct_predictions.csv")
    sorted_csv_rows = sort_drag_predictions(csv_rows)
    split_path = tmp_path / "segment.png"
    split_plot_module.plot_segment(sorted_csv_rows, start_index=0, end_index=len(sorted_csv_rows),
                                   part_number=1, part_count=1, output_path=split_path,
                                   title_prefix="直接力预测", dpi=TEST_IMAGE_DPI)
    assert split_path.is_file()
    assert [row["source_index"] for row in sort_drag_predictions(result.predictions)] == list(indices)
    assert write_drag_comparison_plot(result.predictions, tmp_path / "comparison.png").is_file()
    assert write_drag_comparison_by_flow_speed_plot(result.predictions, tmp_path / "by_speed.png").is_file()
    paths = write_drag_parity_plots(result.predictions, tmp_path, axis_mode="shared")
    assert set(paths) == {"model"}
    assert paths["model"].is_file()
    assert not (tmp_path / "test_drag_parity_baseline.png").exists()


@pytest.mark.parametrize("invalid_value", INVALID_SWITCH_VALUES)
def test_prediction_switch_requires_yaml_boolean(tmp_path: Path, invalid_value: Any) -> None:
    """invalid_value 是字符串/整数/空值；配置、模型和 Dataset 必须明确拒绝这些伪布尔值。"""

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"model": {"predict_coefficient": invalid_value}}), encoding="utf-8")
    with pytest.raises(ValueError, match="predict_coefficient"):
        load_config(path)
    with pytest.raises(ValueError, match="predict_coefficient"):
        HydroTransformer(**TEST_MODEL_CONFIG, predict_coefficient=invalid_value)
    with pytest.raises(ValueError, match="predict_coefficient"):
        HydroDataset(tmp_path / "missing.jsonl", predict_coefficient=invalid_value)


def test_legacy_v6_defaults_to_coefficients_and_rejects_cross_mode(tmp_path: Path) -> None:
    """旧 v6 缺少开关时仍按系数模型加载；双向跨模式加载都必须拒绝。"""

    torch.manual_seed(TEST_SEED)
    coefficient_model = HydroTransformer(**TEST_MODEL_CONFIG)
    force_model = HydroTransformer(**TEST_MODEL_CONFIG, predict_coefficient=False)
    legacy_config = asdict(coefficient_model.config)
    del legacy_config["predict_coefficient"]
    legacy = tmp_path / "legacy.pt"
    torch.save({"checkpoint_version": CHECKPOINT_VERSION, "model_config": legacy_config,
                "model_state": coefficient_model.state_dict()}, legacy)
    restored = HydroTransformer(**legacy_config)
    load_checkpoint(legacy, restored)
    assert restored.config.predict_coefficient is True
    for name, parameter in coefficient_model.state_dict().items():
        torch.testing.assert_close(parameter, restored.state_dict()[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="predict_coefficient"):
        load_checkpoint(legacy, force_model)

    direct = tmp_path / "force.pt"
    torch.save({"checkpoint_version": CHECKPOINT_VERSION, "model_config": asdict(force_model.config),
                "model_state": force_model.state_dict()}, direct)
    with pytest.raises(ValueError, match="predict_coefficient"):
        load_checkpoint(direct, coefficient_model)


@pytest.mark.parametrize("training_mode", TEST_TRAINING_MODES)
def test_train_evaluate_and_plant_plot_without_physics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forbid_physics: None, training_mode: str,
) -> None:
    """training_mode 覆盖三文件划分和 CV 主入口；完整运行均封锁传统物理调用。"""

    managed_root = tmp_path / "artifacts"
    output_dir = managed_root / "run"
    dataset_path = _write_dataset(tmp_path / "samples.jsonl", "all", TEST_FLOW_SPEEDS)
    split_paths = {
        role: _write_dataset(tmp_path / f"{role}.jsonl", role, (speed,))
        for role, speed in zip(("train", "validation", "test"), TEST_FLOW_SPEEDS)
    }
    configuration = {
        "mode": training_mode, "seed": TEST_SEED,
        "data": {"dataset_path": str(dataset_path), "physics_config_path": None},
        "model": {**TEST_MODEL_CONFIG, "predict_coefficient": False},
        "training": {"max_epochs": TEST_EPOCHS, "batch_size": TEST_BATCH_SIZE,
                     "early_stopping_patience": TEST_EPOCHS, "device": "cpu", "mirror_augmentation": True},
        "cross_validation": {"split_mode": "flow_speed"},
        "predefined_split": {f"{role}_dataset_path": str(path) for role, path in split_paths.items()},
        "output": {"artifact_dir": str(output_dir)},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(configuration), encoding="utf-8")
    monkeypatch.setattr(train_module, "DEFAULT_MANAGED_ARTIFACT_ROOT", managed_root)
    monkeypatch.setattr(sys, "argv", ["model.train", "--config", str(config_path)])
    train_module.main()

    # 检查主入口记录真实模式和空物理配置；跨折聚合文件使用 plant_forces 名称。
    fold_name = "predefined" if training_mode == "predefined" else "fold_0"
    prefix = "predefined" if training_mode == "predefined" else "cv"
    checkpoint_path = output_dir / fold_name / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["model_config"]["predict_coefficient"] is False
    assert checkpoint["checkpoint_metadata"]["physical_config"] is None
    assert (output_dir / f"{prefix}_plant_forces.csv").is_file()
    assert not list(output_dir.rglob("*baseline.png"))

    # 独立 evaluate 从 checkpoint 恢复模式，无需在 CLI 重新指定开关或物理文件。
    evaluation_dir = tmp_path / "evaluation"
    evaluation_data = split_paths["test"] if training_mode == "predefined" else dataset_path
    monkeypatch.setattr(sys, "argv", ["model.evaluate", "--checkpoint", str(checkpoint_path),
                                     "--data", str(evaluation_data),
                                     "--output-dir", str(evaluation_dir), "--device", "cpu"])
    evaluate_module.main()
    context = json.loads((evaluation_dir / "evaluation_context.json").read_text(encoding="utf-8"))
    assert context["predict_coefficient"] is False and context["physical_config"] is None
    with (evaluation_dir / "evaluation_plant_forces.csv").open(encoding="utf-8", newline="") as handle:
        assert all(float(row["predicted_plant_drag"]) >= 0 for row in csv.DictReader(handle))

    # 逐株解释脚本读取真实输出，图的色条必须标为力（N），且保留实际模型的总力之和。
    model, scaler, metadata = plotting_module.load_model_bundle(checkpoint_path, TEST_DEVICE)
    plot_config = replace(plotting_module.load_script_config(plotting_module.DEFAULT_CONFIG_PATH),
                          samples_dataset_path=dataset_path, output_directory=tmp_path / "plots",
                          heatmap_grid_size=TEST_HEATMAP_GRID_SIZE, image_dpi=TEST_IMAGE_DPI,
                          figure_size_inches=TEST_FIGURE_SIZE)
    predictions = plotting_module.predict_all_samples(plot_config, model, scaler, metadata, TEST_DEVICE)
    prediction = predictions[0]
    assert prediction.coefficients is None and prediction.predict_coefficient is False
    assert prediction.plant_drag.sum() == pytest.approx(prediction.predicted_drag)
    np.testing.assert_array_equal(prediction.plot_values, prediction.plant_drag)
    plot_config.output_directory.mkdir()
    display_positions = plotting_module.to_display_coordinates(np.asarray(build_hex_coordinates()))
    normalization = plotting_module.make_point_normalizations(predictions, False)[0]
    point_path = plot_config.output_directory / "point_forces.png"
    plotting_module.plot_point_coefficients(prediction, display_positions, normalization, plot_config, point_path)
    assert point_path.is_file()
    field = plotting_module.build_gaussian_field(prediction, display_positions, plot_config.gaussian_sigma,
                                                plot_config.gaussian_boundary_padding_rings, TEST_HEATMAP_GRID_SIZE)
    gaussian_path = plot_config.output_directory / "gaussian_force.png"
    plotting_module.plot_gaussian_influence(prediction, field, normalization, plot_config, gaussian_path)
    assert gaussian_path.is_file()
