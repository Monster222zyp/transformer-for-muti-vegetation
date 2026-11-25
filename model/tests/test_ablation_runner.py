"""批量消融运行器测试；仅创建临时文件和模拟子进程，不启动任何模型训练。"""

from __future__ import annotations

import copy
import csv
import io
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest
import yaml

from model import run_ablation as runner


# 人造数据和指标集中声明；这些是运行器 fixture，不是正式实验结果。
TEST_SEED = 42
TEST_FOLDS = 2
TEST_MAX_EPOCHS = 1
TEST_MISSING_MAPE = float("nan")
TEST_R2 = -0.25  # 合法负 R² 必须保留，不能误当作缺失值。
TEST_CASE_COUNT = 26
TEST_COEFFICIENT_CASE_COUNT = 10
TEST_BASELINE_MAPES = {"mlp": 8.0, "ridge": 9.0, "svr": 10.0, "random_forest": 11.0,
                       "sonnenwald_2019": 12.0, "etminan_2017": 13.0, "liu_wang_2024": 14.0}
TEST_FAILURE_EXIT_CODE = 7
TEST_DIRECT_FORCE_MAPE = 7.0  # 用独立分数验证直接力工况进入汇总，不与系数基准并列最优。
TEST_SWITCH_COMBINATIONS = {
    (True, True, True), (True, False, True),
    (False, True, True), (False, False, True), (True, True, False),
}
TEST_FIXED_MODEL_SWITCHES = (
    "use_conditional_layernorm", "condition_value_on_global", "condition_relative_value_on_global",
)
TEST_MODERN_SWITCHES = ("use_gated_attention", "use_quest", "use_derf")
TEST_MODERN_SPLIT_MODES = ("sample", "plant_count")
TEST_MODERN_CASE_COUNT = 40
TEST_PLANT_COUNTS = (1, 1, 2, 2, 3, 3, 4, 4)
TEST_MODEL_IDS = (1, 2, 1, 3, 2, 4, 3, 4)  # 刻意让两种分组方式产生不同的公共索引。


def _arguments(tmp_path: Path) -> list[str]:
    """创建轻量配置与假数据，返回该临时批次的 CLI 参数，不加载 HydroDataset。"""
    data = tmp_path / "dataset.jsonl"
    data.write_text("".join(
        json.dumps({"sample_id": f"sample_{index}", "model_id": model_id, "plants": [{}] * count}) + "\n"
        for index, (model_id, count) in enumerate(zip(TEST_MODEL_IDS, TEST_PLANT_COUNTS, strict=True))
    ), encoding="utf-8")
    config = tmp_path / "base.yaml"
    config.write_text(yaml.safe_dump({
        "data": {"dataset_path": str(data)}, "seed": TEST_SEED,
        "training": {"max_epochs": TEST_MAX_EPOCHS},
        "baselines": {"write_plots": False},
        "cross_validation": {"n_splits": TEST_FOLDS},
    }), encoding="utf-8")
    return ["--config", str(config), "--output-dir", str(tmp_path / "batch with spaces"), "--python", sys.executable, "--quiet"]


def _read_comparison(root: Path) -> list[dict[str, str]]:
    """以 Excel 可读的 UTF-8 BOM 编码回读 root 比较表。"""
    with (root / "comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _simulate_training(command: list[str], log_path: Path, quiet: bool) -> int:
    """用 command 指向的实际 YAML 构造完整 fixture 产物，模拟训练成功返回 0。"""
    config_path = Path(command[command.index("--config") + 1])
    artifacts = Path(command[command.index("--artifact-dir") + 1])
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    artifacts.mkdir(parents=True, exist_ok=True)
    relative = config["model"]["use_relative_value"]
    score = 5.0 + int(not config["model"]["use_rope"]) + int(not relative)
    if not config["model"]["predict_coefficient"]:
        score = TEST_DIRECT_FORCE_MAPE
    estimator = config["estimator"]
    if estimator != runner.TRANSFORMER_ESTIMATOR:
        score = TEST_BASELINE_MAPES[estimator]
    metrics = {
        "estimator": estimator,
        "split_mode": config["cross_validation"]["split_mode"], "final_retraining_performed": True,
        # 折指标故意与 aggregate 明显不同，验证比较表不去平均或取第一折。
        "aggregate": {"MAPE_D": score if relative else TEST_MISSING_MAPE, "R2": TEST_R2,
                      "RMSE_D": 0.2, "MAPE_coverage": 1.0},
        "folds": [{"fold": fold, "MAPE_D": 99.0, "R2": 0.99} for fold in range(TEST_FOLDS)],
    }
    (artifacts / "cv_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    runner.write_json(artifacts / "resolved_config.json", config)
    checkpoint_name = "final_model.pt" if estimator == runner.TRANSFORMER_ESTIMATOR else "final_model.joblib"
    (artifacts / checkpoint_name).write_bytes(b"fixture only; not a real checkpoint")
    if estimator != runner.TRANSFORMER_ESTIMATOR:
        metrics["final_model_sha256"] = runner.sha256(artifacts / checkpoint_name)
        metrics["final_model_size_bytes"] = (artifacts / checkpoint_name).stat().st_size
        (artifacts / "cv_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    log_path.write_text("仅模拟训练器产物\n", encoding="utf-8")
    return 0


def test_all_eighteen_configs_and_metric_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证十个 Transformer 和八个 baseline 的配置、命令分流与统一汇总。"""
    arguments = _arguments(tmp_path)
    root = Path(arguments[arguments.index("--output-dir") + 1])
    assert runner.main([*arguments, "--dry-run"]) == 0
    plan = runner.read_json(root / runner.MANIFEST_NAME)
    assert len(plan["cases"]) == TEST_CASE_COUNT
    observed = set()
    observed_baselines = set()
    reference = None
    for spec in plan["cases"]:
        config = yaml.safe_load((root / spec["case_id"] / runner.CONFIG_NAME).read_text(encoding="utf-8"))
        if spec["estimator"] == runner.TRANSFORMER_ESTIMATOR:
            observed.add((config["cross_validation"]["split_mode"], config["model"]["use_rope"],
                          config["model"]["use_relative_value"], config["model"]["predict_coefficient"]))
        else:
            observed_baselines.add((spec["split_mode"], spec["estimator"]))
            assert spec["use_rope"] is spec["use_relative_value"] is None
        command = runner.training_command(Path(sys.executable), root, spec)
        if spec["estimator"] == runner.TRANSFORMER_ESTIMATOR:
            assert command[command.index("-m") + 1] == "model.train"
        else:
            assert command[command.index("-m") + 1] == "model.train_baseline"
            assert command[command.index("--estimator") + 1] == spec["estimator"]
        # 每种划分只有一个直接力实验，该实验除 predict_coefficient 外的布尔开关全为真。
        if not config["model"]["predict_coefficient"]:
            assert config["model"]["use_rope"] is config["model"]["use_relative_value"] is True
        assert all(config["model"][key] is True for key in TEST_FIXED_MODEL_SWITCHES)
        assert all(config["model"][key] is False for key in TEST_MODERN_SWITCHES)
        # 去掉三个实验开关、划分方式和产物路径，剩余配置必须逐项相同。
        normalized = copy.deepcopy(config)
        assert normalized["model"].pop("shared_coefficient") is spec["case_id"].endswith("__shared_coefficient")
        normalized.pop("estimator")
        for key in ("use_rope", "use_relative_value", "predict_coefficient"):
            normalized["model"].pop(key)
        normalized["cross_validation"].pop("split_mode")
        normalized["output"].pop("artifact_dir")
        reference = normalized if reference is None else reference
        assert normalized == reference
        assert not (root / spec["case_id"] / runner.ARTIFACTS_NAME).exists()
    assert observed == {(split, *switches) for split in runner.SPLIT_MODES for switches in TEST_SWITCH_COMBINATIONS}
    assert observed_baselines == {(split, name) for split in runner.SPLIT_MODES for name in TEST_BASELINE_MAPES}
    assert runner.read_json(root / runner.SHARED_SPLITS_NAME) == plan["shared_splits"]
    assert all(row["status"] == "prepared" and row["MAPE_D"] == "" for row in _read_comparison(root))
    monkeypatch.setattr(runner, "execute_training", _simulate_training)
    assert runner.main(arguments) == 0
    rows = _read_comparison(root)
    assert len(rows) == TEST_CASE_COUNT and all(row["status"] == "completed" for row in rows)
    assert sum(row["predict_coefficient"] == "False" for row in rows) == TEST_CASE_COUNT - TEST_COEFFICIENT_CASE_COUNT
    assert sum(row["predict_coefficient"] == "True" for row in rows) == TEST_COEFFICIENT_CASE_COUNT
    assert all(float(row["R2"]) == TEST_R2 for row in rows)
    assert sum(row["MAPE_D"] == "" for row in rows) == 6
    assert {float(row["MAPE_D"]) for row in rows if row["MAPE_D"]} == {5.0, 6.0, TEST_DIRECT_FORCE_MAPE, *TEST_BASELINE_MAPES.values()}
    assert sum(row["best_MAPE_D_in_split"] == "True" for row in rows) == 2
    comparison = (root / "comparison.md").read_text(encoding="utf-8")
    assert f"# {TEST_CASE_COUNT} 工况" in comparison and "| predict_coefficient |" in comparison
    assert (root / runner.ARTIFACTS_NAME / "comparison.csv").read_bytes() == (root / "comparison.csv").read_bytes()
    # 再次执行只能跳过全部已完整完成的工况，不重复清理或训练。
    def unexpected(*args: object) -> int:
        pytest.fail("已完成工况不应再次启动训练")
    monkeypatch.setattr(runner, "execute_training", unexpected)
    assert runner.main(arguments) == 0
    assert runner.main([*arguments, "--summarize-only"]) == 0


def test_modern_suite_uses_all_combinations_and_shared_grouped_splits(tmp_path, monkeypatch):
    """验证 modern 包含原有矩阵并追加七种新组合，两种划分共用同一配置集合。"""
    arguments = _arguments(tmp_path)
    root = Path(arguments[arguments.index("--output-dir") + 1])
    modern_arguments = [*arguments, "--suite", "modern"]
    assert runner.main([*modern_arguments, "--dry-run"]) == 0
    plan = runner.read_json(root / runner.MANIFEST_NAME)
    assert plan["suite"] == "modern"
    splits = plan["shared_splits"]["splits"]
    assert set(splits) == set(TEST_MODERN_SPLIT_MODES)
    assert splits["sample"] != splits["plant_count"]
    assert len({spec["case_id"] for spec in plan["cases"]}) == TEST_MODERN_CASE_COUNT
    legacy_cases = runner.case_specs()
    assert plan["cases"][:len(legacy_cases)] == legacy_cases

    expected = set(product((False, True), repeat=len(TEST_MODERN_SWITCHES)))
    for split in TEST_MODERN_SPLIT_MODES:
        observed = set()
        for spec in plan["cases"]:
            if spec["split_mode"] != split:
                continue
            config = yaml.safe_load((root / spec["case_id"] / runner.CONFIG_NAME).read_text(encoding="utf-8"))
            assert config["estimator"] == spec["estimator"]
            assert config["cross_validation"]["split_mode"] == split
            assert config["cross_validation"]["split_manifest_path"] == str(root / runner.SHARED_SPLITS_NAME)
            if spec["estimator"] != runner.TRANSFORMER_ESTIMATOR:
                continue
            if not (spec["use_rope"] and spec["use_relative_value"] and spec["predict_coefficient"]):
                continue
            switches = tuple(config["model"][key] for key in TEST_MODERN_SWITCHES)
            assert switches == tuple(spec.get(key, False) for key in TEST_MODERN_SWITCHES)
            observed.add(switches)
        assert observed == expected

    # 模拟训练成功后，比较表应记录各组件并按两种划分独立标记最优值。
    monkeypatch.setattr(runner, "execute_training", _simulate_training)
    assert runner.main(modern_arguments) == 0
    assert runner.main([*arguments, "--summarize-only"]) == 0
    rows = _read_comparison(root)
    assert len(rows) == TEST_MODERN_CASE_COUNT and all(row["status"] == "completed" for row in rows)
    assert all({row[key] for row in rows if row["estimator"] == runner.TRANSFORMER_ESTIMATOR} == {"False", "True"}
               for key in TEST_MODERN_SWITCHES)
    for split in TEST_MODERN_SPLIT_MODES:
        assert sum(row["split_mode"] == split and row["best_MAPE_D_in_split"] == "True" for row in rows) == 8


def test_failure_continues_and_only_failed_case_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一次非零退出不能阻断其他工况；续跑只重试失败工况。"""
    arguments = _arguments(tmp_path)
    calls = []
    def first_attempt(command: list[str], log: Path, quiet: bool) -> int:
        calls.append(command)
        return TEST_FAILURE_EXIT_CODE if len(calls) == 1 else _simulate_training(command, log, quiet)
    monkeypatch.setattr(runner, "execute_training", first_attempt)
    assert runner.main(arguments) == 1
    root = Path(arguments[arguments.index("--output-dir") + 1])
    assert len(calls) == TEST_CASE_COUNT
    assert [row["status"] for row in _read_comparison(root)].count("completed") == TEST_CASE_COUNT - 1
    calls.clear()
    def retry(command: list[str], log: Path, quiet: bool) -> int:
        calls.append(command)
        return _simulate_training(command, log, quiet)
    monkeypatch.setattr(runner, "execute_training", retry)
    assert runner.main(arguments) == 0
    assert len(calls) == 1


def test_comparison_plots_align_splits_and_preserve_negative_r2(tmp_path, monkeypatch):
    """双向图按配置对齐两种划分，负 R² 和缺失一侧仍保持正确方向与标注。"""
    from matplotlib.figure import Figure
    from matplotlib.colors import to_rgba
    original_save = Figure.savefig
    figures = {}
    rows = []
    for spec in runner.case_specs():
        if spec["case_id"] not in {
            "sample__rope_on__relative_value_on", "plant_count__rope_on__relative_value_on",
            "sample__baseline_ridge", "plant_count__baseline_ridge",
        }:
            continue
        row = {**spec, "status": "completed"}
        for metric, _ in runner.COMPARISON_METRICS:
            row[metric] = 10.0 if spec["split_mode"] == "sample" else 20.0
        row["R2"] = -0.4 if spec["split_mode"] == "sample" else -0.2
        if spec["case_id"] == "sample__baseline_ridge":
            row.update(dict.fromkeys((metric for metric, _ in runner.COMPARISON_METRICS), None))
        rows.append(row)

    def inspect_plot(figure, path, **kwargs):
        """保存真实图片，同时检验左右方向、负值文字和缺失项占位。"""
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        widths = [patch.get_width() for patch in axis.patches]
        assert widths[0] < 0 and all(width > 0 for width in widths[1:])
        assert len(axis.get_yticklabels()) == 2
        assert any(text.get_text() == "—" for text in axis.texts)
        assert [handle.get_facecolor() for handle in axis.get_legend().legend_handles] == [
            to_rgba(runner.COMPARISON_COLORS[split]) for split in runner.SPLIT_MODES
        ]
        figures[Path(path).name] = [text.get_text() for text in axis.texts]
        return original_save(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect_plot)
    runner.write_comparison_plots(tmp_path, rows)
    for metric, _ in runner.COMPARISON_METRICS:
        assert (tmp_path / "artifacts" / f"comparison_{metric}.png").stat().st_size > 1000
    assert {"-0.4", "-0.2"} <= set(figures["comparison_R2.png.tmp"])


def test_legacy_suite_overrides_model_switches_in_base_config(tmp_path: Path) -> None:
    """legacy 使用矩阵规定的开关，并把实际需要的物理文件纳入批次身份。"""

    arguments = _arguments(tmp_path)
    config_path = Path(arguments[arguments.index("--config") + 1])
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base["model"] = {key: False for key in (
        "use_rope", "use_relative_value", "predict_coefficient", *TEST_FIXED_MODEL_SWITCHES,
    )}
    base["model"].update(dict.fromkeys(TEST_MODERN_SWITCHES, True))
    config_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    assert runner.main([*arguments, "--dry-run"]) == 0
    root = Path(arguments[arguments.index("--output-dir") + 1])
    plan = runner.read_json(root / runner.MANIFEST_NAME)

    # 物理文件由全部工况的需求决定，不能因基准 YAML 设为 false 而漏掉续跑校验。
    assert plan["base_config"]["data"]["physics_config_path"] in plan["input_sha256"]
    for spec in plan["cases"]:
        config = yaml.safe_load((root / spec["case_id"] / runner.CONFIG_NAME).read_text(encoding="utf-8"))
        assert config["model"]["predict_coefficient"] is spec["predict_coefficient"]
        assert all(config["model"][key] is True for key in TEST_FIXED_MODEL_SWITCHES)
        assert all(config["model"][key] is False for key in TEST_MODERN_SWITCHES)
        if not spec["predict_coefficient"] and spec["estimator"] == runner.TRANSFORMER_ESTIMATOR:
            assert config["model"]["use_rope"] is config["model"]["use_relative_value"] is True
        elif spec["predict_coefficient"]:
            assert "__predict_coefficient_off" not in spec["case_id"]


def test_coefficient_cases_require_physical_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """capsys 捕获错误；含系数模式的整个批次不能沿用直接力配置中的 null 物理路径。"""

    arguments = _arguments(tmp_path)
    config_path = Path(arguments[arguments.index("--config") + 1])
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base["model"] = {"predict_coefficient": False}
    base["data"]["physics_config_path"] = None
    config_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    assert runner.main([*arguments, "--dry-run"]) == 1
    assert "physics_config_path" in capsys.readouterr().err
    root = Path(arguments[arguments.index("--output-dir") + 1])
    assert not (root / runner.MANIFEST_NAME).exists()


def test_partial_cv_is_not_complete_and_changed_data_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """进程零退出但全量重训未完成时须失败；已有批次不能混入被改动的数据。"""
    arguments = _arguments(tmp_path)
    def partial(command: list[str], log: Path, quiet: bool) -> int:
        _simulate_training(command, log, quiet)
        artifacts = Path(command[command.index("--artifact-dir") + 1])
        path = artifacts / "cv_metrics.json"
        payload = runner.read_json(path)
        payload["final_retraining_performed"] = False
        runner.write_json(path, payload)
        return 0
    monkeypatch.setattr(runner, "execute_training", partial)
    assert runner.main([*arguments, "--fail-fast"]) == 1
    root = Path(arguments[arguments.index("--output-dir") + 1])
    rows = _read_comparison(root)
    assert rows[0]["status"] == "failed" and rows[0]["MAPE_D"] == ""
    assert all(row["status"] == "prepared" for row in rows[1:])
    data = tmp_path / "dataset.jsonl"
    data.write_text(data.read_text(encoding="utf-8") + json.dumps({"sample_id": "new_sample", "plants": [{}]}) + "\n", encoding="utf-8")
    assert runner.main([*arguments, "--dry-run"]) == 1
    # 仅汇总历史结果不要求当前数据仍保持不变，也不启动子进程。
    assert runner.main([*arguments, "--summarize-only"]) == 0


def test_subprocess_uses_argument_list_and_utf8_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """路径含空格时不经过 shell；中文输出同时被正确写入日志。"""
    captured = {}
    class FakeProcess:
        """最小 Popen 替身，提供输出流和进程生命周期方法。"""
        def __init__(self, command: list[str], **kwargs: object):
            captured.update(command=command, **kwargs)
            self.stdout = io.StringIO("中文训练日志\n")
        def wait(self, timeout: object = None) -> int:
            return 0
        def poll(self) -> int:
            return 0
    monkeypatch.setattr(subprocess, "Popen", FakeProcess)
    command = [sys.executable, "-u", "-m", "model.train", "--config", str(tmp_path / "path with spaces" / "config.yaml")]
    log = tmp_path / "training.log"
    assert runner.execute_training(command, log, quiet=True) == 0
    assert captured["command"] == command and captured["shell"] is False
    assert captured["cwd"] == runner.REPO_ROOT
    assert captured["env"]["PYTHONIOENCODING"] == "utf-8"
    assert "中文训练日志" in log.read_text(encoding="utf-8")


def test_interrupt_preserves_finished_cases_and_records_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """用户中断时记录 interrupted 并退出，不继续启动下一个工况。"""
    arguments = _arguments(tmp_path)
    def interrupted(command: list[str], log: Path, quiet: bool) -> int:
        raise KeyboardInterrupt
    monkeypatch.setattr(runner, "execute_training", interrupted)
    assert runner.main(arguments) == 130
    root = Path(arguments[arguments.index("--output-dir") + 1])
    rows = _read_comparison(root)
    assert rows[0]["status"] == "interrupted" and rows[0]["exit_code"] == "130"
    assert all(row["status"] == "prepared" for row in rows[1:])


def test_unowned_output_directory_is_not_modified(tmp_path: Path) -> None:
    """非空且不属于当前运行器的目录必须拒绝，不能清理用户已有文件。"""
    arguments = _arguments(tmp_path)
    root = Path(arguments[arguments.index("--output-dir") + 1])
    root.mkdir()
    important = root / "existing_model.pt"
    important.write_bytes(b"user original content")
    assert runner.main([*arguments, "--dry-run"]) == 1
    assert important.read_bytes() == b"user original content"
    assert list(root.iterdir()) == [important]
