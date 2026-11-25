"""Directional Attention Mask 消融运行器测试；仅使用临时目录和模拟训练，不启动真实训练。"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
from pathlib import Path

import pytest
import yaml

from model import run_ablation as base_runner
from model import run_directional_mask_ablation as runner
from model.models.attention import (
    DEFAULT_DIRECTIONAL_SOFT_ACTIVATION,
    DIRECTIONAL_ATTENTION_MODES,
    DIRECTIONAL_SOFT_ACTIVATIONS,
)
from model.models.model import MODERN_COMPONENT_DEFAULTS


# 轻量测试夹具常量；均用于临时目录验证，不触碰用户正式训练产物。
TEST_SEED = 42
TEST_FOLDS = 2
TEST_MAX_EPOCHS = 1
TEST_PLANT_COUNTS = (1, 1, 2, 2, 3, 3, 4, 4)
TEST_MODEL_IDS = (1, 2, 1, 3, 2, 4, 3, 4)
TEST_CASE_COUNT = 10
TEST_MASK_MODES_AND_ACTIVATIONS = (
    ("none", None),
    ("hard", None),
    ("soft", "relu"),
    ("soft", "squared_relu"),
    ("soft", "log1p_relu"),
)
TEST_REQUIRED_TRUE_SWITCHES = (
    "use_rope",
    "use_relative_value",
    "predict_coefficient",
    "use_conditional_layernorm",
    "condition_value_on_global",
    "condition_relative_value_on_global",
)
TEST_REQUIRED_FALSE_SWITCHES = (
    "shared_coefficient",
    *MODERN_COMPONENT_DEFAULTS,
)


def _create_base_fixture(tmp_path: Path, model_overrides: dict | None = None,
                         physics_path: str | None = "default") -> tuple[Path, Path, Path]:
    """创建临时 JSONL 数据集与最小 base.yaml，返回 (dataset_path, config_path, output_dir)。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("".join(
        json.dumps({"sample_id": f"sample_{index}", "model_id": model_id, "plants": [{}] * count}) + "\n"
        for index, (model_id, count) in enumerate(zip(TEST_MODEL_IDS, TEST_PLANT_COUNTS, strict=True))
    ), encoding="utf-8")
    payload: dict = {
        "data": {"dataset_path": str(dataset)},
        "seed": TEST_SEED,
        "training": {"max_epochs": TEST_MAX_EPOCHS},
        "baselines": {"write_plots": False},
        "cross_validation": {"n_splits": TEST_FOLDS},
    }
    if physics_path != "default":
        payload["data"]["physics_config_path"] = physics_path
    if model_overrides is not None:
        payload["model"] = model_overrides
    config = tmp_path / "base.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    output_dir = tmp_path / "mask batch with spaces"
    return dataset, config, output_dir


def _make_namespace(config: Path, output_dir: Path, **overrides: object) -> argparse.Namespace:
    """构造供 build_plan 使用的参数对象，不依赖尚未实现的 CLI 解析器。"""
    defaults: dict[str, object] = {
        "config": config,
        "output_dir": output_dir,
        "python": Path(sys.executable),
        "data": None,
        "device": None,
        "max_epochs": None,
        "batch_size": None,
        "seed": None,
        "n_splits": None,
        "soft_strength": None,
        "dry_run": False,
        "summarize_only": False,
        "fail_fast": False,
        "quiet": True,
        "rerun_completed": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_case_specs_and_case_configs_enforce_fixed_switches_and_mask_matrix(tmp_path: Path) -> None:
    """即使基准 YAML 改乱全部开关，10 个工况仍强制采用 A 方案并覆盖 5 种 mask 配置。"""
    mangled_model = {
        **dict.fromkeys(TEST_REQUIRED_TRUE_SWITCHES, False),
        **dict.fromkeys(TEST_REQUIRED_FALSE_SWITCHES, True),
        "directional_attention_mode": "none",
        "directional_soft_activation": "log1p_relu",
    }
    _, config_path, output_dir = _create_base_fixture(tmp_path, model_overrides=mangled_model)
    plan = runner.build_plan(_make_namespace(config_path, output_dir))
    runner.validate_output_root(output_dir)
    prepared = runner.prepare_batch(output_dir, plan)

    assert prepared["kind"] == runner.MANIFEST_KIND
    assert len(prepared["cases"]) == TEST_CASE_COUNT
    assert prepared["base_config"]["data"]["physics_config_path"] in prepared["input_sha256"]
    assert str(Path(runner.__file__).resolve()) in prepared["input_sha256"]
    assert runner.read_json(output_dir / base_runner.SHARED_SPLITS_NAME) == prepared["shared_splits"]
    assert set(prepared["shared_splits"]["splits"]) == set(base_runner.SPLIT_MODES)

    observed = set()
    reference = None
    for spec in prepared["cases"]:
        cfg = yaml.safe_load((output_dir / spec["case_id"] / base_runner.CONFIG_NAME).read_text(encoding="utf-8"))
        assert cfg["estimator"] == base_runner.TRANSFORMER_ESTIMATOR
        assert all(cfg["model"][key] is True for key in TEST_REQUIRED_TRUE_SWITCHES)
        assert all(cfg["model"][key] is False for key in TEST_REQUIRED_FALSE_SWITCHES)
        mode = cfg["model"]["directional_attention_mode"]
        activation = cfg["model"]["directional_soft_activation"]
        assert mode in DIRECTIONAL_ATTENTION_MODES
        assert activation in DIRECTIONAL_SOFT_ACTIVATIONS
        assert cfg["model"]["directional_soft_strength"] >= 0.0
        if mode == "soft":
            assert activation == spec["directional_soft_activation"]
        else:
            assert spec["directional_soft_activation"] is None
            assert activation == DEFAULT_DIRECTIONAL_SOFT_ACTIVATION

        observed.add((spec["split_mode"], mode, spec["directional_soft_activation"]))
        command = runner.training_command(Path(sys.executable), output_dir, spec)
        assert command[command.index("-m") + 1] == "model.train"
        assert command[command.index("--mode") + 1] == "cv"
        assert command[command.index("--config") + 1] == str(output_dir / spec["case_id"] / base_runner.CONFIG_NAME)
        assert command[command.index("--artifact-dir") + 1] == str(output_dir / spec["case_id"] / base_runner.ARTIFACTS_NAME)

        # 去掉 mask 模式、soft 函数、划分方式和产物路径后，10 份配置必须完全相同。
        normalized = copy.deepcopy(cfg)
        normalized["model"].pop("directional_attention_mode")
        normalized["model"].pop("directional_soft_activation")
        normalized["cross_validation"].pop("split_mode")
        normalized["output"].pop("artifact_dir")
        reference = normalized if reference is None else reference
        assert normalized == reference

    expected = {
        (split, mode, activation)
        for split in base_runner.SPLIT_MODES
        for mode, activation in TEST_MASK_MODES_AND_ACTIVATIONS
    }
    assert observed == expected


@pytest.mark.parametrize("invalid_strength", (-0.1, float("nan"), float("inf"), float("-inf")))
def test_soft_strength_override_and_validation(tmp_path: Path, invalid_strength: float) -> None:
    """合法 --soft-strength 正确写入配置；负数、NaN 或无穷大必须被拒绝。"""
    _, config_path, output_dir = _create_base_fixture(tmp_path)
    valid_plan = runner.build_plan(_make_namespace(config_path, output_dir, soft_strength=2.5))
    assert valid_plan["base_config"]["model"]["directional_soft_strength"] == pytest.approx(2.5)
    soft_spec = next(spec for spec in valid_plan["cases"] if spec["directional_attention_mode"] == "soft")
    soft_cfg = runner.case_config(valid_plan, soft_spec, output_dir)
    assert soft_cfg["model"]["directional_soft_strength"] == pytest.approx(2.5)

    with pytest.raises(ValueError, match="soft_strength"):
        runner.build_plan(_make_namespace(config_path, output_dir, soft_strength=invalid_strength))
    assert not (output_dir / base_runner.MANIFEST_NAME).exists()


def test_null_physics_config_path_is_rejected(tmp_path: Path) -> None:
    """所有工况均为系数模式，data.physics_config_path 为 null 时必须拒绝并阻止建批次。"""
    _, config_path, output_dir = _create_base_fixture(tmp_path, physics_path=None)
    with pytest.raises(ValueError, match="physics_config_path"):
        runner.build_plan(_make_namespace(config_path, output_dir))
    assert not (output_dir / base_runner.MANIFEST_NAME).exists()


def test_unowned_or_legacy_ablation_directory_is_rejected(tmp_path: Path) -> None:
    """普通非空目录及 run_ablation.py 拥有的旧批次目录均必须拒绝，且不修改原文件。"""
    plain_dir = tmp_path / "plain_non_empty"
    plain_dir.mkdir()
    marker = plain_dir / "keep.txt"
    marker.write_text("original", encoding="utf-8")
    with pytest.raises(ValueError, match="输出目录非空"):
        runner.validate_output_root(plain_dir)
    assert marker.read_text(encoding="utf-8") == "original"

    legacy_dir = tmp_path / "legacy_ablation"
    legacy_dir.mkdir()
    legacy_manifest = legacy_dir / base_runner.MANIFEST_NAME
    legacy_manifest.write_text(json.dumps({"kind": base_runner.MANIFEST_KIND}), encoding="utf-8")
    with pytest.raises(ValueError, match="输出目录非空"):
        runner.validate_output_root(legacy_dir)
    assert json.loads(legacy_manifest.read_text(encoding="utf-8"))["kind"] == base_runner.MANIFEST_KIND


TEST_MASK_SCORES: dict[tuple[str, str | None], float] = {
    ("none", None): 11.0,
    ("hard", None): 8.0,
    ("soft", "relu"): 7.5,
    ("soft", "squared_relu"): 9.0,
    ("soft", "log1p_relu"): 8.5,
}
TEST_NEGATIVE_R2 = -0.35
TEST_FAILURE_EXIT_CODE = 7


def _cli_arguments(tmp_path: Path, **fixture_kwargs: object) -> tuple[list[str], Path, Path]:
    """构造完整 CLI 参数，返回 (argv, dataset_path, output_dir)。"""
    dataset, config, output_dir = _create_base_fixture(tmp_path, **fixture_kwargs)
    argv = [
        "--config", str(config),
        "--output-dir", str(output_dir),
        "--python", sys.executable,
        "--quiet",
    ]
    return argv, dataset, output_dir


def _read_comparison(root: Path) -> list[dict[str, str]]:
    """按 UTF-8 BOM 读取 comparison.csv。"""
    with (root / "comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _simulate_training(command: list[str], log_path: Path, quiet: bool) -> int:
    """用 command 指向的真实配置构造完整模拟产物，不启动真实模型训练。"""
    config_path = Path(command[command.index("--config") + 1])
    artifacts = Path(command[command.index("--artifact-dir") + 1])
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    artifacts.mkdir(parents=True, exist_ok=True)
    mode = cfg["model"]["directional_attention_mode"]
    activation = cfg["model"]["directional_soft_activation"] if mode == "soft" else None
    split_offset = 0.0 if cfg["cross_validation"]["split_mode"] == "sample" else 5.0
    mape = TEST_MASK_SCORES[(mode, activation)] + split_offset
    r2 = TEST_NEGATIVE_R2 if (mode, activation) == ("none", None) else round(1.0 - mape / 100.0, 4)
    metrics = {
        "estimator": base_runner.TRANSFORMER_ESTIMATOR,
        "split_mode": cfg["cross_validation"]["split_mode"],
        "final_retraining_performed": True,
        "aggregate": {
            "MAPE_D": mape,
            "R2": r2,
            "MAE_D": 0.12,
            "RMSE_D": 0.25,
            "sMAPE_D": mape + 0.5,
            "MAPE_coverage": 1.0,
        },
        # 故意写入与 aggregate 不同的折指标，验证汇总表只取 aggregate。
        "folds": [{"fold": fold, "MAPE_D": 99.0, "R2": 0.99} for fold in range(TEST_FOLDS)],
    }
    (artifacts / "cv_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    runner.write_json(artifacts / "resolved_config.json", cfg)
    (artifacts / "final_model.pt").write_bytes(b"fixture checkpoint")
    log_path.write_text("模拟训练完成\n", encoding="utf-8")
    return 0


def test_dry_run_full_run_resume_and_comparison_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """端到端验证 --dry-run、完整执行、comparison.csv/.md 内容与已完成跳过。"""
    argv, _, root = _cli_arguments(tmp_path)
    assert runner.main([*argv, "--dry-run"]) == 0
    rows = _read_comparison(root)
    assert len(rows) == TEST_CASE_COUNT
    assert all(row["status"] == "prepared" and row["MAPE_D"] == "" for row in rows)
    assert all(not (root / row["case_id"] / base_runner.ARTIFACTS_NAME).exists() for row in rows)

    monkeypatch.setattr(runner, "execute_training", _simulate_training)
    assert runner.main(argv) == 0
    rows = _read_comparison(root)
    assert len(rows) == TEST_CASE_COUNT
    assert all(row["status"] == "completed" for row in rows)

    # none/hard 行不展示误导性的 soft 参数；soft 行如实展示激活函数与强度。
    for row in rows:
        if row["directional_attention_mode"] == "soft":
            assert row["directional_soft_activation"] in DIRECTIONAL_SOFT_ACTIVATIONS
            assert float(row["directional_soft_strength"]) == pytest.approx(1.0)
        else:
            assert row["directional_soft_activation"] == ""
            assert row["directional_soft_strength"] == ""

    # 两种划分分别标记唯一最优 MAPE_D（soft+relu）与 R2，并保留合法负 R²。
    for split in base_runner.SPLIT_MODES:
        split_rows = [row for row in rows if row["split_mode"] == split]
        best_mape = [row for row in split_rows if row["best_MAPE_D_in_split"] == "True"]
        best_r2 = [row for row in split_rows if row["best_R2_in_split"] == "True"]
        assert len(best_mape) == 1 and best_mape[0]["directional_soft_activation"] == "relu"
        assert len(best_r2) == 1 and best_r2[0]["directional_soft_activation"] == "relu"
        none_row = next(row for row in split_rows if row["directional_attention_mode"] == "none")
        assert float(none_row["R2"]) == pytest.approx(TEST_NEGATIVE_R2)

    markdown = (root / "comparison.md").read_text(encoding="utf-8")
    assert f"# {TEST_CASE_COUNT} 工况 Directional Attention Mask 消融比较" in markdown
    assert "| none | — | — |" in markdown
    assert "| soft | squared_relu | 1 |" in markdown or "| soft | squared_relu | 1.0 |" in markdown
    assert (root / base_runner.ARTIFACTS_NAME / "comparison.csv").read_bytes() == (root / "comparison.csv").read_bytes()
    assert "(../sample__mask_none/artifacts/)" in (root / base_runner.ARTIFACTS_NAME / "comparison.md").read_text(encoding="utf-8")

    # 再次运行应跳过全部已完成工况；--summarize-only 也不触发训练。
    def unexpected(*args: object) -> int:
        pytest.fail("已完成工况不应再次启动训练")

    monkeypatch.setattr(runner, "execute_training", unexpected)
    assert runner.main(argv) == 0
    assert runner.main([*argv, "--summarize-only"]) == 0


def test_comparison_plots_align_splits_and_preserve_negative_r2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """双向图按 mask 配置对齐 sample（左）与 plant_count（右），保留负 R² 与缺失占位。"""
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    original_save = Figure.savefig
    figures: dict[str, list[str]] = {}
    rows = []
    for spec in runner.case_specs():
        row = {**spec, "status": "completed"}
        for metric, _ in base_runner.COMPARISON_METRICS:
            row[metric] = 10.0 if spec["split_mode"] == "sample" else 20.0
        row["R2"] = -0.4 if spec["split_mode"] == "sample" else -0.2
        if spec["case_id"] == "sample__mask_hard":
            row.update(dict.fromkeys((metric for metric, _ in base_runner.COMPARISON_METRICS), None))
        rows.append(row)

    def inspect_plot(figure: Figure, path: object, **kwargs: object) -> object:
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        labels = [tick.get_text() for tick in axis.get_yticklabels()]
        assert labels == [runner.MASK_LABELS[(mode, act)] for _, mode, act in runner.MASK_VARIANTS]
        # sample 侧 4 根柱为负宽，plant_count 侧 5 根柱为正宽；缺失的 sample__mask_hard 显示 "—"
        widths = [patch.get_width() for patch in axis.patches]
        assert sum(w < 0 for w in widths) == 4
        assert sum(w > 0 for w in widths) == 5
        assert any(text.get_text() == "—" for text in axis.texts)
        assert [handle.get_facecolor() for handle in axis.get_legend().legend_handles] == [
            to_rgba(base_runner.COMPARISON_COLORS[split]) for split in base_runner.SPLIT_MODES
        ]
        figures[Path(str(path)).name] = [text.get_text() for text in axis.texts]
        return original_save(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect_plot)
    runner.write_comparison_plots(tmp_path, rows)
    for metric, _ in base_runner.COMPARISON_METRICS:
        assert (tmp_path / base_runner.ARTIFACTS_NAME / f"comparison_{metric}.png").stat().st_size > 1000
    assert {"-0.4", "-0.2"} <= set(figures["comparison_R2.png.tmp"])


def test_failure_continues_partial_cv_fails_changed_data_rejected_and_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证失败不阻断续跑、未完成全量重训判定失败、数据篡改拒绝混跑与中断状态记录。"""
    # 1. 首个工况失败不阻断其余 9 个；续跑只重试失败工况。
    argv_retry, _, root_retry = _cli_arguments(tmp_path / "retry")
    calls: list[list[str]] = []

    def fail_first(command: list[str], log: Path, quiet: bool) -> int:
        calls.append(command)
        return TEST_FAILURE_EXIT_CODE if len(calls) == 1 else _simulate_training(command, log, quiet)

    monkeypatch.setattr(runner, "execute_training", fail_first)
    assert runner.main(argv_retry) == 1
    assert len(calls) == TEST_CASE_COUNT
    assert [row["status"] for row in _read_comparison(root_retry)].count("completed") == TEST_CASE_COUNT - 1

    calls.clear()
    monkeypatch.setattr(runner, "execute_training", lambda cmd, log, q: (calls.append(cmd), _simulate_training(cmd, log, q))[1])
    assert runner.main(argv_retry) == 0
    assert len(calls) == 1

    # 2. 进程返回 0 但 final_retraining_performed=False 必须标为 failed；篡改数据后拒绝继续但允许 --summarize-only。
    argv_partial, dataset_partial, root_partial = _cli_arguments(tmp_path / "partial")

    def partial_cv(command: list[str], log: Path, quiet: bool) -> int:
        _simulate_training(command, log, quiet)
        artifacts = Path(command[command.index("--artifact-dir") + 1])
        metrics_path = artifacts / "cv_metrics.json"
        payload = runner.read_json(metrics_path)
        payload["final_retraining_performed"] = False
        runner.write_json(metrics_path, payload)
        return 0

    monkeypatch.setattr(runner, "execute_training", partial_cv)
    assert runner.main([*argv_partial, "--fail-fast"]) == 1
    rows = _read_comparison(root_partial)
    assert rows[0]["status"] == "failed" and rows[0]["MAPE_D"] == ""
    assert all(row["status"] == "prepared" for row in rows[1:])

    dataset_partial.write_text(
        dataset_partial.read_text(encoding="utf-8") + json.dumps({"sample_id": "extra", "model_id": 99, "plants": [{}]}) + "\n",
        encoding="utf-8",
    )
    assert runner.main([*argv_partial, "--dry-run"]) == 1
    assert runner.main([*argv_partial, "--summarize-only"]) == 0

    # 3. KeyboardInterrupt 标为 interrupted / exit_code=130 并立即停止。
    argv_int, _, root_int = _cli_arguments(tmp_path / "interrupt")

    def raise_interrupt(command: list[str], log: Path, quiet: bool) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "execute_training", raise_interrupt)
    assert runner.main(argv_int) == 130
    rows_int = _read_comparison(root_int)
    assert rows_int[0]["status"] == "interrupted" and rows_int[0]["exit_code"] == "130"
    assert all(row["status"] == "prepared" for row in rows_int[1:])


def test_data_cli_override_works_when_yaml_dataset_is_null_and_empty_paths_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """YAML 中 dataset_path 为 null 时 --data 仍须生效；空字符串路径须报明确 ValueError。"""
    dataset, config_path, output_dir = _create_base_fixture(tmp_path / "override")
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base["data"]["dataset_path"] = None
    config_path.write_text(yaml.safe_dump(base), encoding="utf-8")

    # 通过 --data 提供真实数据集时，--dry-run 必须成功。
    argv = [
        "--config", str(config_path),
        "--data", str(dataset),
        "--output-dir", str(output_dir),
        "--python", sys.executable,
        "--quiet",
    ]
    assert runner.main([*argv, "--dry-run"]) == 0
    assert (output_dir / base_runner.MANIFEST_NAME).is_file()

    # 空字符串或纯空白 physics_config_path / dataset_path 均须返回 1 且不泄露目录读取错误。
    for bad_key in ("physics_config_path", "dataset_path"):
        bad_dir = tmp_path / f"bad_{bad_key}"
        _, bad_cfg, bad_out = _create_base_fixture(bad_dir)
        payload = yaml.safe_load(bad_cfg.read_text(encoding="utf-8"))
        payload["data"][bad_key] = "   "
        bad_cfg.write_text(yaml.safe_dump(payload), encoding="utf-8")
        assert runner.main([
            "--config", str(bad_cfg), "--output-dir", str(bad_out),
            "--python", sys.executable, "--dry-run",
        ]) == 1
        assert bad_key in capsys.readouterr().err
        assert not (bad_out / base_runner.MANIFEST_NAME).exists()


def test_cli_rejections_mid_run_tampering_write_plots_and_zero_soft_strength(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """覆盖 CLI 层拒绝、运行中篡改拦截、main() 绘图链路及 soft_strength=0.0 展示。"""
    # 1. CLI 拒绝非法 --soft-strength、null physics 与 legacy 目录（且 legacy 目录不残留 .batch.lock）。
    argv_bad, _, root_bad = _cli_arguments(tmp_path / "cli_bad")
    assert runner.main([*argv_bad, "--soft-strength", "-1.0", "--dry-run"]) == 1
    assert "soft_strength" in capsys.readouterr().err
    assert not (root_bad / base_runner.MANIFEST_NAME).exists()

    argv_null_phys, _, root_null_phys = _cli_arguments(tmp_path / "cli_null_phys", physics_path=None)
    assert runner.main([*argv_null_phys, "--dry-run"]) == 1
    assert "physics_config_path" in capsys.readouterr().err
    assert not (root_null_phys / base_runner.MANIFEST_NAME).exists()

    legacy_dir = tmp_path / "cli_legacy"
    legacy_dir.mkdir()
    legacy_manifest = legacy_dir / base_runner.MANIFEST_NAME
    legacy_manifest.write_text(json.dumps({"kind": base_runner.MANIFEST_KIND}), encoding="utf-8")
    _, cfg_for_legacy, _ = _create_base_fixture(tmp_path / "cli_legacy_cfg")
    assert runner.main(["--config", str(cfg_for_legacy), "--output-dir", str(legacy_dir), "--dry-run"]) == 1
    assert list(legacy_dir.iterdir()) == [legacy_manifest]

    # 2. 运行中途篡改 dataset.jsonl 与 shared_splits.json 均须在下一工况启动前立即中止。
    argv_tamper_data, dataset_tamper, _ = _cli_arguments(tmp_path / "tamper_data")
    tamper_calls = 0

    def mutate_dataset_after_first(command: list[str], log: Path, quiet: bool) -> int:
        nonlocal tamper_calls
        tamper_calls += 1
        code = _simulate_training(command, log, quiet)
        if tamper_calls == 1:
            dataset_tamper.write_text(
                dataset_tamper.read_text(encoding="utf-8") + json.dumps({"sample_id": "mid", "model_id": 88, "plants": [{}]}) + "\n",
                encoding="utf-8",
            )
        return code

    monkeypatch.setattr(runner, "execute_training", mutate_dataset_after_first)
    assert runner.main(argv_tamper_data) == 1
    assert tamper_calls == 1

    argv_tamper_split, _, root_tamper_split = _cli_arguments(tmp_path / "tamper_split")
    split_calls = 0

    def mutate_splits_after_first(command: list[str], log: Path, quiet: bool) -> int:
        nonlocal split_calls
        split_calls += 1
        code = _simulate_training(command, log, quiet)
        if split_calls == 1:
            split_path = root_tamper_split / base_runner.SHARED_SPLITS_NAME
            split_payload = runner.read_json(split_path)
            split_payload["tampered"] = True
            runner.write_json(split_path, split_payload)
        return code

    monkeypatch.setattr(runner, "execute_training", mutate_splits_after_first)
    assert runner.main(argv_tamper_split) == 1
    assert split_calls == 1

    # 3. 启用 write_plots=True 与 --soft-strength 0.0 跑通 main() 与 --summarize-only，0 不得变成空白或 "—"。
    dataset_z, cfg_z, root_z = _create_base_fixture(tmp_path / "plots_zero")
    payload_z = yaml.safe_load(cfg_z.read_text(encoding="utf-8"))
    payload_z["baselines"]["write_plots"] = True
    cfg_z.write_text(yaml.safe_dump(payload_z), encoding="utf-8")
    argv_z = [
        "--config", str(cfg_z), "--output-dir", str(root_z),
        "--python", sys.executable, "--soft-strength", "0.0", "--quiet",
    ]
    monkeypatch.setattr(runner, "execute_training", _simulate_training)
    assert runner.main(argv_z) == 0
    for metric, _ in base_runner.COMPARISON_METRICS:
        assert (root_z / base_runner.ARTIFACTS_NAME / f"comparison_{metric}.png").stat().st_size > 1000
    rows_z = _read_comparison(root_z)
    for row in rows_z:
        if row["directional_attention_mode"] == "soft":
            assert row["directional_soft_strength"] == "0.0"
        else:
            assert row["directional_soft_strength"] == ""
    md_z = (root_z / "comparison.md").read_text(encoding="utf-8")
    assert "| soft | relu | 0 |" in md_z
    assert runner.main([*argv_z, "--summarize-only"]) == 0
