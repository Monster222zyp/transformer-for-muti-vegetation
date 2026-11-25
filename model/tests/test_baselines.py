"""四种 baseline 的真实训练、公共分组、镜像特征和模型恢复回归测试。"""

from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from Experiment.generator import ROTATION_MAPPING
from model import evaluate_baseline, run_ablation, train_baseline
from model.baselines import (
    BASELINE_NAMES, NearConstantSafeStandardScaler, create_regressor, encode_dataset,
    encode_sample, feature_schema, load_bundle, metrics_for_rows, predict_rows, training_arrays,
)
from model.hydro.rigid_cylinder_baselines import RIGID_BASELINE_NAMES
from model.hydro import data as data_module
from model.hydro.data import HydroDataset, MirrorTrainingDataset
from model.hydro.geometry import POINT_COUNT, ROW_LENGTHS, build_hex_coordinates
from model.hydro.physics import PhysicalConfig
from model.train import _prepare_cross_validation_splits, _write_fold_manifest
from model.training.config import load_config
from model.training.split_manifest import make_split_manifest, manifest_fingerprint


# fixture 参数集中定义；所有训练和产物只位于 pytest 临时目录。
TEST_SEED = 42
TEST_FOLDS = 2
TEST_GRID_INDICES = (0, 5, 18, 31)
TEST_SPEEDS = (0.1, 0.2, 0.3, 0.4)
TEST_ANGLES = (0.0, 17.5)
TEST_EI_REFERENCE = 5.907e-6
TEST_MLP_ITERATIONS = 2
TEST_FOREST_TREES = 3
TEST_SPLITS = ("sample", "plant_count")
TEST_FEATURE_COUNT = 223
TEST_NUMERICAL_TOLERANCE = 2.0e-5


def _forbid_physics(*args, **kwargs):
    """args/kwargs 接受任意物理接口参数；调用即失败，避免缓存把错误调用掩盖掉。"""

    raise AssertionError("传统 baseline 不得加载物理配置或调用传统力求解器。")


@pytest.fixture
def prepared_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """生成四种株数、四档流速和两个角度的 schema3 数据，供真实分组与训练使用。"""

    monkeypatch.setattr(data_module, "load_physical_config", _forbid_physics)
    monkeypatch.setattr(PhysicalConfig, "single_drag_for_angle", _forbid_physics)
    coordinates = np.asarray(build_hex_coordinates())
    records = []
    for count in range(1, len(TEST_GRID_INDICES) + 1):
        for speed in TEST_SPEEDS:
            for angle in TEST_ANGLES:
                radians = np.deg2rad(angle)
                cosine, sine = np.cos(radians), np.sin(radians)
                plants = []
                for plant_index, grid_index in enumerate(TEST_GRID_INDICES[:count]):
                    x, y = coordinates[grid_index]
                    plants.append({
                        "plant_index": plant_index, "grid_index": grid_index,
                        "x": float(x * cosine + y * sine), "y": float(-x * sine + y * cosine),
                        "angle": angle, "stiffness": TEST_EI_REFERENCE * (plant_index + 1),
                    })
                records.append({
                    "schema_version": 3, "sample_id": f"count_{count}_speed_{speed}_angle_{angle}",
                    "model_id": count, "angle": angle, "flow_speed": speed,
                    "vegetation_layout": "".join("1" if index in TEST_GRID_INDICES[:count] else "0" for index in range(POINT_COUNT)),
                    "plants": plants,
                    "measurements": {"TX": 0, "TY": 0, "TZ": 0, "FY_0": 0, "FZ": 0,
                                     "FX_0": count * speed**2 * (1 + np.cos(radians))},
                })
    path = tmp_path / "dataset.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    config = load_config(None)
    config["data"].update(dataset_path=str(path), physics_config_path=None)
    config["seed"] = TEST_SEED
    config["model"].update(predict_coefficient=False, stiffness_reference_nm2=TEST_EI_REFERENCE)
    config["cross_validation"].update(n_splits=TEST_FOLDS)
    config["training"].update(max_epochs=TEST_MLP_ITERATIONS, mirror_augmentation=True)
    config["baselines"]["write_plots"] = False
    config["baselines"]["mlp"].update(max_iter=TEST_MLP_ITERATIONS, batch_size=2)
    config["baselines"]["random_forest"].update(n_estimators=TEST_FOREST_TREES, n_jobs=1)
    manifest = make_split_manifest(path, records, TEST_SPLITS, config["cross_validation"], TEST_SEED)
    manifest_path = tmp_path / "shared_splits.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    config["cross_validation"].update(split_manifest_path=str(manifest_path),
                                     split_manifest_fingerprint=manifest_fingerprint(manifest))
    return HydroDataset(path, predict_coefficient=False), config


def _csv_rows(path: Path):
    """path 指向训练预测 CSV；返回普通字典行，供检查样本角色和数值。"""

    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_slot_features_and_fractional_angle_mirror(prepared_data):
    """用独立的六角映射验证小数角镜像、EI 对齐、空槽，以及对逐株顺序不敏感。"""

    dataset, config = prepared_data
    schema = feature_schema(config)
    sample_index = len(dataset) - 1
    sample = dataset[sample_index]
    encoded = encode_sample(sample, schema)
    assert encoded.shape == (TEST_FEATURE_COUNT,)
    matrix = encoded[:-1].reshape(POINT_COUNT, -1)
    assert set(np.flatnonzero(matrix[:, 0])) == set(TEST_GRID_INDICES)
    np.testing.assert_allclose(matrix[list(TEST_GRID_INDICES), -1], np.log(np.arange(1, len(TEST_GRID_INDICES) + 1)), atol=TEST_NUMERICAL_TOLERANCE)
    assert np.all(matrix[matrix[:, 0] == 0] == 0)
    reordered = copy.deepcopy(sample)
    for field in ("positions", "plant_angles", "plant_stiffness", "plant_mask"):
        reordered[field] = reordered[field].flip(0)
    reordered["vegetation_layout"] = "0" * POINT_COUNT
    np.testing.assert_array_equal(encode_sample(reordered, schema), encoded)

    # 17.5°镜像后规范点阵需要“行内反射 + 逆60°旋转”，不是单纯反转 layout。
    reflected_slots = {}
    offset = 0
    for row_length in ROW_LENGTHS:
        for column in range(row_length):
            reflected_slots[offset + column] = offset + row_length - 1 - column
        offset += row_length
    inverse_rotation = {target: source for source, target in ROTATION_MAPPING.items()}
    expected_slots = [inverse_rotation[reflected_slots[index]] for index in TEST_GRID_INDICES]
    mirrored = MirrorTrainingDataset(dataset)[len(dataset) + sample_index]
    mirrored_matrix = encode_sample(mirrored, schema)[:-1].reshape(POINT_COUNT, -1)
    assert set(np.flatnonzero(mirrored_matrix[:, 0])) == set(expected_slots)
    np.testing.assert_allclose(mirrored_matrix[expected_slots, -1], np.log(np.arange(1, len(TEST_GRID_INDICES) + 1)), atol=TEST_NUMERICAL_TOLERANCE)


@pytest.mark.parametrize("estimator", BASELINE_NAMES)
@pytest.mark.parametrize("split_mode", TEST_SPLITS)
def test_four_baselines_train_restore_and_share_assignments(tmp_path: Path, prepared_data, estimator, split_mode):
    """estimator/split_mode 覆盖八个真实小模型工况，共享 Transformer 的精确 fold 清单。"""

    dataset, original_config = prepared_data
    config = copy.deepcopy(original_config)
    config["cross_validation"]["split_mode"] = split_mode
    output_dir = tmp_path / f"{split_mode}_{estimator}"
    config["output"]["artifact_dir"] = str(output_dir)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert train_baseline.main(["--config", str(config_path), "--estimator", estimator]) == 0
    summary = json.loads((output_dir / "cv_metrics.json").read_text(encoding="utf-8"))
    is_rigid = estimator in RIGID_BASELINE_NAMES
    assert summary["estimator"] == estimator
    assert summary["final_retraining_performed"] is (not is_rigid)
    assert summary["label_fitting_performed"] is (not is_rigid)
    augmentation_factor = 1 if is_rigid else 2
    assert all(fold["augmented_train_sample_count"] == augmentation_factor * fold["train_sample_count"] for fold in summary["folds"])
    if is_rigid:
        assert summary["final_parameter_snapshot_saved"] is True
        assert (output_dir / "rigid_parameters.json").exists()
    _, splits = _prepare_cross_validation_splits(dataset, config)
    expected_manifest = tmp_path / "expected_assignments.csv"
    _write_fold_manifest(expected_manifest, dataset, splits, split_mode)
    assert (output_dir / "fold_assignments.csv").read_bytes() == expected_manifest.read_bytes()

    # 外层 test 中每个原始样本恰好出现一次；验证和测试均没有镜像 ID 或传统力。
    predictions = _csv_rows(output_dir / "cv_predictions.csv")
    assert len(predictions) == len(dataset)
    assert {row["sample_id"] for row in predictions} == {dataset[index]["sample_id"] for index in range(len(dataset))}
    assert all(row["predict_coefficient"] == "False" and row["isolated_drag"] == "" for row in predictions)
    assert all(np.isfinite(float(row["predicted_drag"])) and float(row["predicted_drag"]) >= 0 for row in predictions)
    numeric_rows = [{"target_drag": float(row["target_drag"]), "predicted_drag": float(row["predicted_drag"])} for row in predictions]
    assert summary["aggregate"]["RMSE_D"] == pytest.approx(metrics_for_rows(numeric_rows)["RMSE_D"])
    assert not list(output_dir.rglob("*plant_forces.csv"))
    assert not list(output_dir.rglob("*plant_coefficients.csv"))

    fold_bundle = load_bundle(output_dir / "fold_0" / "model.joblib")
    features, targets = encode_dataset(dataset, fold_bundle["feature_schema"])
    train_x, train_y = training_arrays(dataset, features, targets, splits[0].train_indices,
                                      fold_bundle["feature_schema"], True)
    fitted = fold_bundle["regressor"]
    if estimator in ("mlp", "svr"):
        np.testing.assert_allclose(fitted.transformer_.mean_, [train_y.mean()])
        fitted = fitted.regressor_
    if estimator != "random_forest" and not is_rigid:
        np.testing.assert_allclose(fitted.named_steps["scaler"].mean_, train_x.mean(axis=0), atol=TEST_NUMERICAL_TOLERANCE)
    if estimator == "mlp":
        assert fitted.named_steps["regressor"].early_stopping is False
    final_bundle = load_bundle(output_dir / "final_model.joblib")
    final_rows = predict_rows(final_bundle, dataset, features, np.arange(len(dataset)))
    assert len(final_rows) == len(dataset)
    restored_rows = predict_rows(fold_bundle, dataset, features, splits[0].test_indices)
    saved_rows = _csv_rows(output_dir / "fold_0" / "test_predictions.csv")
    np.testing.assert_allclose([row["predicted_drag"] for row in restored_rows],
                               [float(row["predicted_drag"]) for row in saved_rows], rtol=0, atol=0)

    # 恢复的 fold 模型只能评估其原始 held-out test，不能把全部训练内样本冒充 test。
    evaluation_dir = tmp_path / "evaluation"
    assert evaluate_baseline.main(["--checkpoint", str(output_dir / "fold_0" / "model.joblib"),
                                   "--output-dir", str(evaluation_dir)]) == 0
    context = json.loads((evaluation_dir / "evaluation_context.json").read_text(encoding="utf-8"))
    assert context["evaluation_scope"] == "held_out"
    assert context["sample_count"] == len(splits[0].test_indices)


def test_shared_split_tampering_preserves_existing_artifacts(tmp_path: Path, prepared_data):
    """清单被修改时应在清理前拒绝运行，已有模型或人工文件不能因此被删除。"""

    _, config = prepared_data
    config["cross_validation"]["split_mode"] = "sample"
    manifest_path = Path(config["cross_validation"]["split_manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["splits"]["sample"][0]["train_indices"].reverse()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    existing = output_dir / "important.txt"
    existing.write_text("用户原文件", encoding="utf-8")
    config["output"]["artifact_dir"] = str(output_dir)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        train_baseline.main(["--config", str(config_path), "--estimator", "ridge"])
    assert existing.read_text(encoding="utf-8") == "用户原文件"


def test_ablation_runs_all_real_baselines_and_compares_artifacts(tmp_path: Path, prepared_data, monkeypatch):
    """保留真实八个 baseline 训练与18工况调度，仅模拟 Transformer 的网络训练成本。"""

    dataset, config = prepared_data
    config["data"]["physics_config_path"] = str(run_ablation.REPO_ROOT / "model" / "configs" / "physical.yaml")
    # 清单由本次 runner 生成；不能引用上一个独立训练 fixture 的外部文件。
    config["cross_validation"].pop("split_manifest_path")
    config["cross_validation"].pop("split_manifest_fingerprint")
    config_path = tmp_path / "batch.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    root = tmp_path / "complete_batch"

    def execute(command, log_path, quiet):
        """command 保留真实 CLI 参数；baseline 调用实际入口，Transformer 仅模拟权重文件。"""

        module = command[command.index("-m") + 1]
        log_path.write_text("集成测试：保留真实 baseline，Transformer 训练使用替身。\n", encoding="utf-8")
        if module == "model.train_baseline":
            return train_baseline.main(command[command.index("--mode"):])
        case_path = Path(command[command.index("--config") + 1])
        case_config = load_config(case_path)
        output = Path(command[command.index("--artifact-dir") + 1])
        output.mkdir(parents=True)
        mode, splits = _prepare_cross_validation_splits(dataset, case_config)
        _write_fold_manifest(output / "fold_assignments.csv", dataset, splits, mode)
        run_ablation.write_json(output / "resolved_config.json", case_config)
        run_ablation.write_json(output / "cv_metrics.json", {
            "split_mode": mode, "final_retraining_performed": True,
            "aggregate": {"MAPE_D": 20.0, "R2": -0.5, "MAPE_coverage": 1.0, "RMSE_D": 0.2, "MAE_D": 0.1},
            "folds": [{"fold": split.fold} for split in splits],
        })
        (output / "final_model.pt").write_bytes(b"Transformer training fixture")
        return 0

    monkeypatch.setattr(run_ablation, "execute_training", execute)
    arguments = ["--config", str(config_path), "--output-dir", str(root), "--python", sys.executable, "--quiet"]
    assert run_ablation.main(arguments) == 0
    plan = run_ablation.read_json(root / run_ablation.MANIFEST_NAME)
    assert len(plan["cases"]) == 24
    manifest_bytes = {}
    for spec in plan["cases"]:
        artifacts = root / spec["case_id"] / run_ablation.ARTIFACTS_NAME
        actual = (artifacts / "fold_assignments.csv").read_bytes()
        expected = manifest_bytes.setdefault(spec["split_mode"], actual)
        assert actual == expected
        assert run_ablation.completed_metrics(root, plan, spec)
    rows = run_ablation.write_comparison(root, plan)
    assert len(rows) == 24 and all(row["status"] == "completed" for row in rows)
    assert {row["estimator"] for row in rows} == {"transformer", *BASELINE_NAMES}
    run_ablation.write_comparison_plots(root, rows)
    for metric, _ in run_ablation.COMPARISON_METRICS:
        assert (root / "artifacts" / f"comparison_{metric}.png").stat().st_size > 1000

    def already_completed(*args, **kwargs):
        """完成的完整批次再次执行时不应重新清理或训练任何算法。"""

        pytest.fail("完成的 baseline/Transformer 工况不应重复执行。")
    monkeypatch.setattr(run_ablation, "execute_training", already_completed)
    assert run_ablation.main(arguments) == 0
    # 独立 baseline 配置变化会使已完成结果失效，不会悄悄混入原汇总。
    baseline_spec = next(spec for spec in plan["cases"] if spec["estimator"] == "ridge")
    resolved_path = root / baseline_spec["case_id"] / "artifacts" / "resolved_config.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    resolved["baselines"]["ridge"]["alpha"] *= 2
    run_ablation.write_json(resolved_path, resolved)
    assert not run_ablation.completed_metrics(root, plan, baseline_spec)
    # 全量模型即使仍非空，内容被损坏也不能被跳过或作为完整结果参与排名。
    rf_spec = next(spec for spec in plan["cases"] if spec["estimator"] == "random_forest")
    broken = root / rf_spec["case_id"] / "artifacts" / "final_model.joblib"
    broken.write_bytes(b"broken joblib")
    assert not run_ablation.completed_metrics(root, plan, rf_spec)


def test_ridge_does_not_explode_on_float32_reference_stiffness_column():
    """复现中心格点在训练集仅含 float32 参考刚度、测试集出现其他刚度时的 Ridge 爆炸场景。"""

    config = load_config(None)
    config["model"]["stiffness_reference_nm2"] = TEST_EI_REFERENCE
    schema = feature_schema(config)
    coords = np.asarray(build_hex_coordinates(), dtype=np.float32)

    def make_sample(slots: list[int], stiffness_values: list[float], speed: float) -> dict[str, object]:
        return {
            "schema_version": 3,
            "angle": 0.0,
            "flow_speed": speed,
            "positions": coords[slots],
            "plant_angles": np.zeros(len(slots), dtype=np.float32),
            "plant_stiffness": np.asarray(stiffness_values, dtype=np.float32),
            "plant_mask": np.ones(len(slots), dtype=bool),
        }

    # 1. 验证 float32 参考刚度编码后的 log_relative_ei 严格为 0.0，无 -2.85e-8 残差。
    center_slot = 18
    ref_sample = make_sample([0, center_slot], [TEST_EI_REFERENCE * 3.0, TEST_EI_REFERENCE], 0.3)
    encoded_ref = encode_sample(ref_sample, schema)
    assert encoded_ref[center_slot * 6 + 5] == 0.0

    # 2. 构造训练集：中心格点只出现参考刚度（与空中心样本混合）；测试集出现不同刚度。
    train_samples = [
        (make_sample([0], [TEST_EI_REFERENCE * 0.2], speed), 1.0 * speed * 10)
        for speed in (0.2, 0.3, 0.4)
    ] + [
        (make_sample([0, center_slot], [TEST_EI_REFERENCE * 3.0, TEST_EI_REFERENCE], speed), 2.5 * speed * 10)
        for speed in (0.2, 0.3, 0.4)
    ]
    train_x = np.stack([encode_sample(sample, schema) for sample, _ in train_samples])
    train_y = np.asarray([target for _, target in train_samples], dtype=np.float64)
    test_x = encode_sample(make_sample([0, center_slot], [TEST_EI_REFERENCE * 3.0, TEST_EI_REFERENCE * 3.5], 0.4), schema)[None, :]

    regressor = create_regressor("ridge", config, seed=TEST_SEED)
    regressor.fit(train_x, train_y)
    prediction = float(regressor.predict(test_x)[0])
    assert np.isfinite(prediction)
    assert 0.0 < prediction < 50.0
    assert regressor.named_steps["scaler"].scale_[center_slot * 6 + 5] == 1.0

    # 3. 即使人为注入 1e-8 量级的浮点噪声列，NearConstantSafeStandardScaler 也应将其 scale_ 置为 1.0。
    noisy_train = train_x.copy()
    noisy_train[3:, center_slot * 6 + 5] = -2.85e-8
    scaler = NearConstantSafeStandardScaler().fit(noisy_train)
    assert scaler.scale_[center_slot * 6 + 5] == 1.0
    noisy_ridge = create_regressor("ridge", config, seed=TEST_SEED).fit(noisy_train, train_y)
    noisy_pred = float(noisy_ridge.predict(test_x)[0])
    assert np.isfinite(noisy_pred)
    assert 0.0 < noisy_pred < 50.0
