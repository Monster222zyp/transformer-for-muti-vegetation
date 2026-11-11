"""独立调参脚本的持久化、目标汇总、探索和真实训练接口测试。"""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from model import tune
from model.training.config import DEFAULT_CONFIG
from model.training.splits import build_cross_validation_splits


# Optuna 是可选依赖；未安装时不影响原有主模型测试。
optuna = pytest.importorskip("optuna")
TEST_SEED = 17
TEST_GROUP_COUNTS = (1, 2, 3)
TEST_SAMPLES_PER_GROUP = 3
TEST_FOLDS = 3
TEST_EPOCHS = 1
TEST_MAPE = 10.0
TEST_STIFFNESS = 5.907e-6
TEST_MULTISEEDS = (17, 18, 19)
TEST_MODEL = {
    "d_model": 16, "n_heads": 2, "n_layers": 1, "ffn_dim": 32,
    "dropout": 0.0, "global_hidden_dim": 8, "plant_encoder_hidden_dim": 8,
    "relative_hidden_dim": 8, "coefficient_hidden_dim": 8,
    "predict_coefficient": False,
}
TEST_SPACE = {"training.learning_rate": {"type": "float", "low": 1e-4, "high": 1e-3, "log": True}}


class TinySearchDataset(Dataset):
    """提供三种水草根数的微型数据，只用于检查调参器与真实训练器衔接。"""

    def __init__(self) -> None:
        """创建确定性样本，避免读取或改动用户的真实实验数据。"""
        self.samples = []
        for count in TEST_GROUP_COUNTS:
            for repeat in range(TEST_SAMPLES_PER_GROUP):
                index = len(self.samples)
                target = torch.tensor(0.2 * count + 0.01 * repeat)
                self.samples.append({
                    "positions": torch.tensor([[float(plant), 0.0] for plant in range(count)]),
                    "single_drag": torch.ones(count), "plant_angles": torch.zeros(count, dtype=torch.long),
                    "plant_mask": torch.ones(count, dtype=torch.bool), "plant_stiffness": torch.ones(count),
                    "global_features": torch.tensor([0.1 + 0.1 * repeat, 0.0, 1.0]),
                    "target_drag": target, "raw_target_drag": target,
                    "sample_id": f"tiny_{index}", "model_id": count, "angle": 0,
                    "flow_speed": 0.1 + 0.1 * repeat, "source_index": index,
                })

    def __len__(self) -> int:
        """返回微型样本数量。"""
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        """按 index 返回一条样本，格式与 HydroDataset 保持一致。"""
        return self.samples[index]


@pytest.fixture
def search_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """替换数据准备入口；tmp_path 隔离产物，monkeypatch 不改任何项目源文件。"""
    dataset = TinySearchDataset()
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["seed"] = TEST_SEED
    config["model"].update(TEST_MODEL)
    config["training"].update({"max_epochs": TEST_EPOCHS, "early_stopping_patience": TEST_EPOCHS, "device": "cpu", "batch_size": 2, "num_workers": 0, "mirror_augmentation": False})
    config["output"]["artifact_dir"] = str(tmp_path / "formal_training")
    counts = [sample["positions"].shape[0] for sample in dataset.samples]
    splits = {mode: build_cross_validation_splits(split_mode=mode, n_samples=len(dataset), plant_counts=counts, n_splits=TEST_FOLDS, seed=TEST_SEED) for mode in tune.SPLIT_MODES}
    identity = {"kind": tune.MANIFEST_KIND, "space": TEST_SPACE, "test_identity": "fixed"}
    monkeypatch.setattr(tune, "prepare_plan", lambda arguments: (copy.deepcopy(config), dataset, splits, copy.deepcopy(identity)))
    monkeypatch.setattr(tune, "DEFAULT_FAILURE_DELAY", 0)
    # 调度与恢复测试保留真实 JSON/数据库逻辑；只跳过重复绘制 PNG 以缩短测试时间。
    monkeypatch.setattr(tune, "write_pareto_plot", lambda points, front, path: None)
    return config, dataset, splits, tmp_path / "search"


def arguments(root: Path, extra: list[str] | None = None) -> object:
    """为 root 创建单次有限试验参数；extra 可覆盖探索或剪枝设置。"""
    return tune.parse_args(["--output-dir", str(root), "--max-trials", "1", "--training-seeds", str(TEST_SEED), *(extra or [])])


def fake_fold_result(config: dict, dataset: Dataset, split: object, mode: str, folder: Path, score_split: str, keep_checkpoints: bool, evaluation_root: Path, score: float = TEST_MAPE) -> dict:
    """生成可恢复的伪训练结果；各参数含义与 evaluate_fold 一致，score 为 MAPE。"""
    # 用不同有效样本数覆盖两种协议等权与样本加权之间的差异。
    count = 1 if mode == "sample" else 3
    result = {"sample_count": count, "mape_valid_count": count, "mape_percentage_sum": score * count, "training_seconds": 0.1, "metrics": {"MAPE_D": score}, "fold": split.fold, "split_mode": mode}
    tune.atomic_json(folder / "result.json", result)
    return result


def load_study(root: Path) -> object:
    """只读加载 root 的持久化试验，供断言状态和分数。"""
    return optuna.load_study(study_name=tune.STUDY_NAME, storage=f"sqlite:///{(root / tune.DATABASE_FILE).as_posix()}")


def test_mape_aggregates_samples_instead_of_fold_means() -> None:
    """不同折大小不应改变逐有效样本平均的既有 MAPE 定义。"""
    small = tune.prediction_statistics([{"target_drag": 1.0, "predicted_drag": 1.1}])
    large = tune.prediction_statistics([{"target_drag": 1.0, "predicted_drag": 1.3}] * 3 + [{"target_drag": 0.0, "predicted_drag": 100.0}])
    combined = tune.aggregate_statistics([small, large])
    assert combined["MAPE_D"] == pytest.approx(25.0)
    assert combined["MAPE_coverage"] == pytest.approx(4 / 5)
    assert combined["mape_valid_count"] == 4


def test_objective_weights_protocols_equally(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """即使 plant_count 有效样本更多，两套协议在目标中仍各占一半。"""
    root = search_plan[-1]

    def evaluate(*args: object) -> dict:
        """把 sample 误差设为 10%，plant_count 设为 40%。"""
        return fake_fold_result(*args, score=10.0 if args[3] == "sample" else 40.0)

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    assert tune.run_search(arguments(root)) == 0
    assert load_study(root).best_value == pytest.approx(25.0)
    best = tune.read_json(root / "best_so_far.json")
    assert best["scores"]["sample"]["MAPE_D"] == 10.0
    assert best["scores"]["plant_count"]["MAPE_D"] == 40.0
    with (root / "trials.csv").open(encoding="utf-8-sig", newline="") as handle:
        assert list(csv.DictReader(handle))[0]["objective_mean_mape"] == "25.0"


def test_interrupt_resumes_finished_folds_and_then_samples_new_combination(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """第二折中断后复用第一折，完整组合完成后再搜索新的参数。"""
    root = search_plan[-1]
    calls = []

    def interrupted(*args: object) -> dict:
        """第一次完成 sample 折，第二次模拟用户 Ctrl+C。"""
        calls.append((args[3], args[2].fold))
        if len(calls) == 2:
            raise KeyboardInterrupt
        return fake_fold_result(*args)

    monkeypatch.setattr(tune, "evaluate_fold", interrupted)
    tune.run_search(arguments(root))
    assert load_study(root).trials[0].state == optuna.trial.TrialState.RUNNING
    assert tune.read_json(root / "best_so_far.json")["trial"] is None

    resumed_calls = []

    def resumed(*args: object) -> dict:
        """记录恢复后真正重新训练的折。"""
        resumed_calls.append((args[3], args[2].fold))
        return fake_fold_result(*args)

    monkeypatch.setattr(tune, "evaluate_fold", resumed)
    tune.run_search(arguments(root))
    assert len(resumed_calls) == TEST_FOLDS * len(tune.SPLIT_MODES) - 1
    assert ("sample", 0) not in resumed_calls
    trials = load_study(root).trials
    assert trials[0].state == optuna.trial.TrialState.FAIL
    assert trials[1].state == optuna.trial.TrialState.COMPLETE
    assert trials[1].user_attrs["resumes_trial"] == 0

    tune.run_search(arguments(root))
    complete = [trial for trial in load_study(root).trials if trial.state == optuna.trial.TrialState.COMPLETE]
    assert len(complete) == 2
    assert complete[0].params != complete[1].params


def test_recovery_queue_is_idempotent_without_graceful_shutdown(search_plan: tuple) -> None:
    """模拟强制结束留下 RUNNING，重复恢复不会反复添加相同重试队列。"""
    study = optuna.create_study()
    trial = study.ask()
    tune.suggest_parameters(trial, TEST_SPACE)
    tune.recover_interrupted(study, TEST_SPACE)
    tune.recover_interrupted(study, TEST_SPACE)
    assert [trial.state for trial in study.trials] == [optuna.trial.TrialState.FAIL, optuna.trial.TrialState.WAITING]


def test_interrupt_after_all_folds_reuses_every_fold(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """全部折已经落盘但总分尚未提交时中断，恢复不能再次训练这些折。"""
    root = search_plan[-1]
    original = tune.evaluate_candidate
    monkeypatch.setattr(tune, "evaluate_fold", fake_fold_result)

    def interrupt_before_commit(*args: object) -> float:
        """先完成真实调度与落盘，再在 Optuna 提交总分之前模拟中断。"""
        original(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(tune, "evaluate_candidate", interrupt_before_commit)
    tune.run_search(arguments(root))
    monkeypatch.setattr(tune, "evaluate_candidate", original)

    def reject_retraining(*args: object) -> dict:
        """恢复时调用训练说明缓存复用失败。"""
        pytest.fail("全部折已完成，不应重新训练")

    monkeypatch.setattr(tune, "evaluate_fold", reject_retraining)
    tune.run_search(arguments(root))
    assert load_study(root).best_value == TEST_MAPE


def test_interrupt_just_after_database_commit_preserves_complete_trial(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """总分刚提交后 Ctrl+C 不应尝试修改已完成记录，且当前最优仍能导出。"""
    root = search_plan[-1]
    monkeypatch.setattr(tune, "evaluate_fold", fake_fold_result)
    original = optuna.study.Study.tell

    def interrupt_after_commit(self: object, *args: object, **kwargs: object) -> object:
        """委托原始 tell 提交，完成状态返回后立刻模拟中断。"""
        result = original(self, *args, **kwargs)
        if result.state == optuna.trial.TrialState.COMPLETE:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(optuna.study.Study, "tell", interrupt_after_commit)
    tune.run_search(arguments(root))
    assert load_study(root).best_trial.state == optuna.trial.TrialState.COMPLETE
    assert tune.read_json(root / "best_so_far.json")["objective_mean_mape"] == TEST_MAPE


def test_pruning_saves_partial_scores_without_updating_best(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """TPE 较差组合在首对折后淘汰，部分分数不会取代完整试验最优值。"""
    config, _, _, root = search_plan
    calls = []

    def evaluate(*args: object) -> dict:
        """基线 10%，后续不同学习率的组合 100%。"""
        calls.append(args[3])
        score = 10.0 if args[0]["training"]["learning_rate"] == config["training"]["learning_rate"] else 100.0
        return fake_fold_result(*args, score=score)

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    tune.run_search(arguments(root, ["--max-trials", "2", "--random-fraction", "0", "--startup-trials", "1", "--prune-after-pairs", "1"]))
    trials = load_study(root).trials
    assert trials[1].state == optuna.trial.TrialState.PRUNED
    assert "scores" not in trials[1].user_attrs
    assert trials[1].user_attrs["partial_scores"]["sample"]["MAPE_D"] == 100.0
    assert len(calls) == TEST_FOLDS * len(tune.SPLIT_MODES) + len(tune.SPLIT_MODES)
    assert tune.read_json(root / "best_so_far.json")["objective_mean_mape"] == 10.0


def test_random_exploration_is_fully_evaluated(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """纯探索模式仍尝试新组合，并完整评价较差的随机组，避免剪枝压缩探索。"""
    config, _, _, root = search_plan

    def evaluate(*args: object) -> dict:
        """给非基线参数更差分数，以检查随机探索组仍能完成全部折。"""
        score = 10.0 if args[0]["training"]["learning_rate"] == config["training"]["learning_rate"] else 100.0
        return fake_fold_result(*args, score=score)

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    tune.run_search(arguments(root, ["--max-trials", "2", "--random-fraction", "1", "--startup-trials", "1", "--prune-after-pairs", "1"]))
    second = load_study(root).trials[1]
    assert second.state == optuna.trial.TrialState.COMPLETE
    assert second.user_attrs["sampling"] == "random"
    assert second.user_attrs["completed_pairs"] == TEST_FOLDS


def test_failed_combination_is_logged_and_search_continues(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟显存不足；失败参数和错误留档，下一组仍能完成。"""
    root = search_plan[-1]
    calls = []

    def evaluate(*args: object) -> dict:
        """第一次抛出训练异常，后续折返回正常结果。"""
        calls.append(args[3])
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return fake_fold_result(*args)

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    tune.run_search(arguments(root, ["--max-trials", "2"]))
    trials = load_study(root).trials
    assert trials[0].state == optuna.trial.TrialState.FAIL
    assert "out of memory" in trials[0].user_attrs["error"]
    assert (root / "errors/trial_000000.txt").exists()
    assert trials[1].state == optuna.trial.TrialState.COMPLETE


def test_invalid_mape_never_enters_best(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """两种协议均无有效 MAPE 样本时记录失败，不把空值或零当作最优。"""
    root = search_plan[-1]

    def evaluate(*args: object) -> dict:
        """返回全零标签对应的零有效数量统计。"""
        result = fake_fold_result(*args)
        result.update({"mape_valid_count": 0, "mape_percentage_sum": 0.0})
        tune.atomic_json(args[4] / "result.json", result)
        return result

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    tune.run_search(arguments(root))
    assert load_study(root).trials[0].state == optuna.trial.TrialState.FAIL
    assert tune.read_json(root / "best_so_far.json")["trial"] is None


def test_manifest_refuses_incompatible_resume(tmp_path: Path) -> None:
    """数据/预算变更后不能悄悄污染已有搜索记录。"""
    original = {"kind": tune.MANIFEST_KIND, "dataset_sha256": "first"}
    tune.ensure_manifest(tmp_path, original)
    with pytest.raises(ValueError, match="身份不一致"):
        tune.ensure_manifest(tmp_path, {**original, "dataset_sha256": "changed"})
    assert tune.read_json(tmp_path / tune.MANIFEST_FILE) == original


def test_duplicate_proposals_are_not_trained(monkeypatch: pytest.MonkeyPatch) -> None:
    """有限空间已评估后，只记录重复提议，不反复执行训练。"""
    storage = optuna.storages.InMemoryStorage()
    study = optuna.create_study(study_name=tune.STUDY_NAME, storage=storage)
    space = {"model.n_layers": {"type": "categorical", "choices": [1]}}
    trial = study.ask()
    tune.suggest_parameters(trial, space)
    study.tell(trial, 10.0)
    monkeypatch.setattr(tune, "MAX_DUPLICATE_PROPOSALS", 2)
    with pytest.raises(RuntimeError, match="耗尽"):
        tune.next_trial(study, storage, space, TEST_SEED, arguments(Path("unused")))
    assert len(study.trials) == 3
    assert all(trial.state == optuna.trial.TrialState.PRUNED for trial in study.trials[1:])


def test_structure_constraints_and_conditional_ffn() -> None:
    """派生 FFN 宽度正确；违反 RoPE 约束的组合在训练前就会被拒绝。"""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["model"].update(TEST_MODEL)
    result = tune.candidate_config(config, {"model.d_model": 32, "ffn_multiplier": 4})
    assert result["model"]["ffn_dim"] == 128
    with pytest.raises(ValueError, match="2D RoPE"):
        tune.candidate_config(config, {"model.d_model": 18, "model.n_heads": 2})


def test_concurrent_runner_is_rejected(tmp_path: Path) -> None:
    """同一目录只能由一个搜索进程写入，锁释放后可以再次运行。"""
    with tune.search_lock(tmp_path):
        with pytest.raises(RuntimeError, match="已有调参进程"):
            with tune.search_lock(tmp_path):
                pytest.fail("不应允许同时持有两把锁")
    with tune.search_lock(tmp_path):
        pass


def test_real_training_integration_and_checkpoint_cleanup(search_plan: tuple) -> None:
    """真实 CPU 训练六个微型折，验证底层接口、预测口径与节省磁盘的清理行为。"""
    root = search_plan[-1]
    tune.run_search(arguments(root, ["--no-pruning"]))
    trial = load_study(root).best_trial
    assert trial.state == optuna.trial.TrialState.COMPLETE
    assert np.isfinite(trial.value)
    evaluation_dir = Path(trial.user_attrs["evaluation_dir"])
    assert len(list(evaluation_dir.glob("seed_*/*/fold_*/result.json"))) == TEST_FOLDS * len(tune.SPLIT_MODES)
    assert len(list(evaluation_dir.glob("seed_*/*/fold_*/predictions.csv"))) == TEST_FOLDS * len(tune.SPLIT_MODES)
    assert not list(evaluation_dir.rglob("*.pt"))


def test_unmocked_plan_reads_jsonl_and_persists_group_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """真实加载 JSONL 和 YAML，验证 CLI 默认空间、数据路径与固定分组身份。"""
    import yaml
    from model.hydro.geometry import POINT_COUNT, build_hex_coordinates

    monkeypatch.setattr(tune, "write_pareto_plot", lambda points, front, path: None)

    # 构造合法 schema3 文件；直接力模式不需要访问物理配置或物理求解器。
    coordinates = build_hex_coordinates()
    records = []
    for count in TEST_GROUP_COUNTS:
        indices = tuple(range(count))
        for repeat in range(TEST_SAMPLES_PER_GROUP):
            records.append({
                "schema_version": 3, "sample_id": f"raw_{count}_{repeat}",
                "model_id": count, "angle": 0, "flow_speed": 0.1 + 0.1 * repeat,
                "vegetation_layout": "".join("1" if index in indices else "0" for index in range(POINT_COUNT)),
                "plants": [{"plant_index": plant, "grid_index": grid, "x": coordinates[grid][0], "y": coordinates[grid][1], "angle": 0, "stiffness": TEST_STIFFNESS} for plant, grid in enumerate(indices)],
                "measurements": {"TX": 0, "TY": 0, "TZ": 0, "FX_0": 0.2 * count, "FY_0": 0, "FZ": 0},
            })
    data = tmp_path / "tiny.jsonl"
    data.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["data"].update({"dataset_path": str(data), "physics_config_path": None})
    config["model"].update(TEST_MODEL)
    config["training"].update({"device": "cpu", "num_workers": 0})
    config["cross_validation"]["n_splits"] = TEST_FOLDS
    config_path = tmp_path / "base.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = arguments(tmp_path / "search", ["--config", str(config_path)])
    resolved, dataset, splits, identity = tune.prepare_plan(args)
    assert len(dataset) == len(records)
    assert resolved["training"]["max_epochs"] == tune.DEFAULT_MAX_EPOCHS
    assert resolved["training"]["early_stopping_patience"] == tune.DEFAULT_PATIENCE
    assert identity["physical_sha256"] is None
    assert identity["space"] == yaml.safe_load(tune.DEFAULT_SEARCH_SPACE.read_text(encoding="utf-8"))
    assert identity["training_seeds"] == [TEST_SEED]
    assert all(len(folds) == TEST_FOLDS for folds in splits.values())
    for split in splits["plant_count"]:
        groups = [set(dataset[int(index)]["positions"].shape[0] for index in indices) for indices in (split.train_indices, split.validation_indices, split.test_indices)]
        assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    # 直接执行一个有限的真实运行，覆盖未替换 prepare_plan 的完整 CLI 接入路径。
    space_path = tmp_path / "space.yaml"
    space_path.write_text(yaml.safe_dump(TEST_SPACE), encoding="utf-8")
    tune.run_search(arguments(tmp_path / "search", ["--config", str(config_path), "--search-space", str(space_path), "--max-epochs", "1", "--patience", "1", "--no-pruning"]))
    assert load_study(tmp_path / "search").best_trial.state == optuna.trial.TrialState.COMPLETE


def test_pareto_strict_dominance_keeps_coordinate_ties() -> None:
    """两项均最小化：交叉优劣保留，同坐标不同解保留，任一项严格劣势可被支配。"""
    points = [
        {"name": "a", "sample_mape": 1.0, "plant_count_mape": 5.0},
        {"name": "a_tie", "sample_mape": 1.0, "plant_count_mape": 5.0},
        {"name": "same_x_worse", "sample_mape": 1.0, "plant_count_mape": 6.0},
        {"name": "b", "sample_mape": 2.0, "plant_count_mape": 3.0},
        {"name": "same_y_worse", "sample_mape": 3.0, "plant_count_mape": 3.0},
        {"name": "c", "sample_mape": 4.0, "plant_count_mape": 1.0},
    ]
    assert {point["name"] for point in tune.pareto_front(points)} == {"a", "a_tie", "b", "c"}
    assert tune.pareto_front([]) == []


def test_multiseed_selects_whole_best_seed_and_front_contains_other_seeds(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """搜索取最佳种子的整组指标；两个单项的最低值不能来自不同种子。"""
    root = search_plan[-1]
    scores = {17: {"sample": 10.0, "plant_count": 100.0}, 18: {"sample": 90.0, "plant_count": 15.0}, 19: {"sample": 95.0, "plant_count": 110.0}}
    plot_events = []
    fold_events = []

    def evaluate(*args: object) -> dict:
        """按训练种子返回交叉优劣的双目标分数，并记录实际划分对象。"""
        seed = args[0]["seed"]
        fold_events.append((seed, args[3], args[2].fold, id(args[2])))
        return fake_fold_result(*args, score=scores[seed][args[3]])

    def record_plot(points: list, front: list, path: Path) -> None:
        """记录每次绘图看到的完整点数量，验证单折训练后即刷新。"""
        plot_events.append((len(points), len(front)))
        with (root / "trials.csv").open(encoding="utf-8-sig", newline="") as handle:
            row = list(csv.DictReader(handle))[-1]
        assert int(row["completed_pairs"] or 0) == len(fold_events) // (len(TEST_MULTISEEDS) * len(tune.SPLIT_MODES))

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    monkeypatch.setattr(tune, "write_pareto_plot", record_plot)
    tune.run_search(arguments(root, ["--training-seeds", *map(str, TEST_MULTISEEDS)]))
    trial = load_study(root).best_trial
    assert trial.value == 52.5
    assert len(load_study(root).directions) == 1
    assert trial.user_attrs["best_seed"] == 18
    assert trial.user_attrs["scores"]["sample"]["MAPE_D"] == 90.0
    assert trial.user_attrs["scores"]["plant_count"]["MAPE_D"] == 15.0
    assert len(trial.user_attrs["seed_results"]) == len(TEST_MULTISEEDS)
    assert trial.user_attrs["completed_seeds"] == len(TEST_MULTISEEDS)
    assert len(fold_events) == TEST_FOLDS * len(tune.SPLIT_MODES) * len(TEST_MULTISEEDS)
    assert len(plot_events) >= len(fold_events)
    assert any(count == 1 for count, _ in plot_events)
    assert plot_events[-1] == (3, 2)
    summary = tune.read_json(root / "best_so_far.json")
    assert {point["seed"] for point in summary["pareto_front"]} == {17, 18}
    assert summary["best_seed"] == 18
    assert summary["evaluated_seed_count"] == 3
    # 三个种子拿到同一组 split 对象，说明未重新抽样训练/验证/评估集合。
    for mode in tune.SPLIT_MODES:
        for fold in range(TEST_FOLDS):
            assert len({identity for _, recorded_mode, recorded_fold, identity in fold_events if recorded_mode == mode and recorded_fold == fold}) == 1
    with (root / "trials.csv").open(encoding="utf-8-sig", newline="") as handle:
        row = list(csv.DictReader(handle))[0]
        assert row["best_seed"] == "18"
        assert len(json.loads(row["seed_results_json"])) == 3


def test_multiseed_interrupt_reuses_each_seed_fold(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """两个种子完成首对折后中断，恢复不会串用种子缓存或重复已完成训练。"""
    root = search_plan[-1]
    calls = []

    def interrupted(*args: object) -> dict:
        """第五次调用发生中断，前四个独立种子折结果均已保存。"""
        calls.append((args[0]["seed"], args[3], args[2].fold))
        if len(calls) == 5:
            raise KeyboardInterrupt
        return fake_fold_result(*args)

    extras = ["--training-seeds", "17", "18"]
    monkeypatch.setattr(tune, "evaluate_fold", interrupted)
    tune.run_search(arguments(root, extras))
    resumed = []

    def evaluate(*args: object) -> dict:
        """只记录恢复后真正需要训练的折。"""
        resumed.append((args[0]["seed"], args[3], args[2].fold))
        return fake_fold_result(*args)

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    tune.run_search(arguments(root, extras))
    assert len(resumed) == TEST_FOLDS * len(tune.SPLIT_MODES) * 2 - 4
    assert not set(calls[:4]) & set(resumed)
    assert load_study(root).best_trial.user_attrs["completed_seeds"] == 2
    summary = tune.read_json(root / "best_so_far.json")
    assert summary["evaluated_seed_count"] == 2


def test_pruning_compares_all_seeds_at_same_progress(search_plan: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    """第一种子很差、第二种子很好时，不应在第二种子尝试前就淘汰这套参数。"""
    config, _, _, root = search_plan

    def evaluate(*args: object) -> dict:
        """基线均为 10；新参数在两个种子下分别为 100 与 5。"""
        baseline = args[0]["training"]["learning_rate"] == config["training"]["learning_rate"]
        score = 10.0 if baseline else (100.0 if args[0]["seed"] == 17 else 5.0)
        return fake_fold_result(*args, score=score)

    monkeypatch.setattr(tune, "evaluate_fold", evaluate)
    tune.run_search(arguments(root, ["--max-trials", "2", "--training-seeds", "17", "18", "--random-fraction", "0", "--startup-trials", "1", "--prune-after-pairs", "1"]))
    second = load_study(root).trials[1]
    assert second.state == optuna.trial.TrialState.COMPLETE
    assert second.value == 5.0
    assert second.user_attrs["best_seed"] == 18


def test_seed_points_exclude_partial_nan_and_deduplicate_recovered_results(tmp_path: Path) -> None:
    """完整种子可以来自尚未结束的 trial，部分/非有限结果不得进前沿，恢复重复点合并。"""
    study = optuna.create_study()
    complete = {"training_seed": 17, "status": "COMPLETE", "scores": {"sample": {"MAPE_D": 10.0}, "plant_count": {"MAPE_D": 20.0}}}
    first = study.ask()
    first.suggest_categorical("model.n_layers", [1])
    first.set_user_attr("seed_results", {"17": complete, "18": {**complete, "training_seed": 18, "status": "RUNNING"}, "19": {**complete, "training_seed": 19, "scores": {"sample": {"MAPE_D": float("nan")}, "plant_count": {"MAPE_D": 1.0}}}})
    study.tell(first, state=optuna.trial.TrialState.FAIL)
    second = study.ask()
    second.suggest_categorical("model.n_layers", [1])
    second.set_user_attr("seed_results", {"17": complete})
    points = tune.completed_seed_points(study, tmp_path)
    assert len(points) == 1
    assert points[0]["trial_numbers"] == [0, 1]
    assert points[0]["seed"] == 17


def test_legacy_report_refresh_preserves_database_and_draws_png(tmp_path: Path) -> None:
    """旧单种子数据库可以单独刷新前沿；原试验值和状态均保持不变。"""
    tune.atomic_json(tmp_path / tune.MANIFEST_FILE, {"kind": tune.LEGACY_MANIFEST_KIND, "seed": TEST_SEED})
    study = optuna.create_study(study_name=tune.STUDY_NAME, storage=f"sqlite:///{(tmp_path / tune.DATABASE_FILE).as_posix()}")
    for layer, x, y in ((1, 10.0, 40.0), (2, 20.0, 20.0), (3, 30.0, 50.0)):
        trial = study.ask()
        trial.suggest_categorical("model.n_layers", [1, 2, 3])
        trial.set_user_attr("scores", {"sample": {"MAPE_D": x}, "plant_count": {"MAPE_D": y}})
        trial.set_user_attr("evaluation_dir", str(tmp_path / f"evaluation_{layer}"))
        study.tell(trial, (x + y) / 2)
    before = [(trial.number, trial.state, trial.value, copy.deepcopy(trial.user_attrs)) for trial in study.trials]
    tune.refresh_pareto(tmp_path)
    after = [(trial.number, trial.state, trial.value, trial.user_attrs) for trial in study.trials]
    assert before == after
    summary = tune.read_json(tmp_path / "best_so_far.json")
    assert summary["objective_mean_mape"] == 20.0
    assert summary["pareto_count"] == 2
    assert summary["evaluated_seed_count"] == 3
    assert all(point["seed"] == TEST_SEED and point["legacy_single_seed"] for point in summary["pareto_front"])
    assert (tmp_path / tune.PARETO_FILENAME).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_legacy_training_resume_requires_separate_multiseed_directory(tmp_path: Path) -> None:
    """旧版评分预算不能直接成为新版多种子总分，清楚说明并保留原身份文件。"""
    legacy = {"kind": tune.LEGACY_MANIFEST_KIND, "seed": TEST_SEED}
    tune.atomic_json(tmp_path / tune.MANIFEST_FILE, legacy)
    with pytest.raises(ValueError, match="旧版单种子"):
        tune.ensure_manifest(tmp_path, {"kind": tune.MANIFEST_KIND})
    assert tune.read_json(tmp_path / tune.MANIFEST_FILE) == legacy


def test_real_multiseed_cpu_training_isolates_seed_results(search_plan: tuple) -> None:
    """真实训练两个种子的全部折，验证实际预测、种子元数据与分层恢复路径。"""
    root = search_plan[-1]
    tune.run_search(arguments(root, ["--training-seeds", "17", "18", "--no-pruning"]))
    trial = load_study(root).best_trial
    records = trial.user_attrs["seed_results"]
    assert set(records) == {"17", "18"}
    assert trial.value == min(record["objective_mean_mape"] for record in records.values())
    prediction_texts = []
    for seed in (17, 18):
        seed_root = Path(records[str(seed)]["evaluation_dir"])
        files = list(seed_root.glob("*/fold_*/result.json"))
        assert len(files) == TEST_FOLDS * len(tune.SPLIT_MODES)
        for path in files:
            result = tune.read_json(path)
            assert result["training_seed"] == seed
            assert result["fold_seed"] == seed + result["fold"]
            assert result["split_seed"] == TEST_SEED
        prediction_texts.append((seed_root / "sample/fold_0/predictions.csv").read_text(encoding="utf-8-sig"))
    assert prediction_texts[0] != prediction_texts[1]


@pytest.mark.parametrize("seeds", [["17", "17"], ["-1"], [str(tune.MAX_SEED)]])
def test_training_seeds_are_unique_valid_uint32(seeds: list[str]) -> None:
    """提前拒绝重复和越界种子，避免训练后才暴露 NumPy 种子错误。"""
    with pytest.raises(SystemExit):
        tune.parse_args(["--training-seeds", *seeds])
