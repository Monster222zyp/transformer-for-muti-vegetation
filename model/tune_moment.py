"""持续搜索使顺流力矩验证 R² 最大的模型配置：python -m model.tune_moment。"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import yaml
from matplotlib.figure import Figure

from model.hydro.data import HydroDataset
from model.train import DEFAULT_CONFIG_PATH, PROJECT_ROOT, _resolve_config_paths
from model.training.config import load_config
from model.training.splits import GroupSplit, build_cross_validation_splits
from model.tune import atomic_json, atomic_text, evaluate_fold, require_optuna, search_lock

OUTPUT = PROJECT_ROOT / "output/moment_r2_joint_search_3d_tz15"
ROUND_AUDIT = PROJECT_ROOT / "文档/工作记录/zyp数据处理20261021/逐轮处理与运动诊断.csv"
MAX_TZ_DIFFERENCE_PERCENT = 15.0
KEEP_CHECKPOINTS = False
MOMENT_COLUMNS = ("sample_id", "target_TZ", "predicted_TZ")
UNLIMITED = 0
GRID_METRES = 0.075
TZ_SIGN = 1
TZ_SCALE = 1.0
HOLDOUT_FRACTION = 0.2
STUDY = "moment_r2_joint_3d_tz_repeatability_v4"
# 只使用流速、转盘角正弦和余弦，不把派生角度特征作为候选。
FIXED_MODEL = {"global_input_dim": 3}
# 所有宽度均让每种头数下的单头宽度是 4 的倍数，避免旋转位置编码产生无效组合。
CHOICES = {
    "global_hidden_dim": [16, 32, 64, 128, 256, 512],
    "plant_encoder_hidden_dim": [16, 32, 64, 128, 256, 512],
    "d_model": [64, 128, 192, 256, 384, 512], "n_heads": [1, 2, 4, 8, 16],
    "n_layers": [1, 2, 3, 4, 6, 8], "ffn_dim": [64, 128, 256, 512, 768, 1024, 1536, 2048],
    "directional_attention_mode": ["none", "soft", "hard"],
    "directional_soft_activation": ["relu", "squared_relu", "log1p_relu"],
    "directional_tolerance": [0.0, 1e-6, 0.01, 0.1, 0.5, 1.0],
}
BOOLEANS = ("predict_coefficient", "use_rope", "use_relative_value", "use_conditional_layernorm",
            "condition_value_on_global", "condition_relative_value_on_global", "use_gated_attention", "use_quest", "use_derf")
# 连续范围依次是下界、上界、是否按对数尺度取样。
RANGES = {"stiffness_reference_nm2": (1e-8, 1e-3, True), "dropout": (0., 0.5, False),
          "directional_soft_strength": (0.01, 100., True)}


# 学习参数参与搜索；设备、工作进程和日志频率沿用 YAML，避免把运行开销当作学习效果。
TRAINING_CHOICES = {"batch_size": [8, 16, 32, 64, 128], "mirror_augmentation": [False, True],
                    "max_epochs": [50, 100, 150, 250, 350, 500],
                    "early_stopping_patience": [10, 20, 30, 50, 75, 100]}
TRAINING_RANGES = {"learning_rate": (1e-5, 3e-3, True), "weight_decay": (1e-8, 1e-2, True),
                   "gradient_clip": (0.1, 10.0, True), "relative_loss_floor_quantile": (0.01, 0.3, False)}


def training_choices(base):
    """base 为训练配置；把 YAML 基准加入离散候选，轮数不能超过用户指定的预算。"""
    choices = {name: sorted(set(values + [base[name]])) for name, values in TRAINING_CHOICES.items()}
    choices["max_epochs"] = [value for value in choices["max_epochs"] if value <= base["max_epochs"]]
    return choices


def suggest_training(trial, base):
    """从独立的 training.* 参数命名空间取样；未搜索的训练器设置保持原值。"""
    settings = dict(base)
    for name, options in training_choices(base).items():
        settings[name] = trial.suggest_categorical(f"training.{name}", options)
    for name, (minimum, maximum, logarithmic) in TRAINING_RANGES.items():
        # 允许自定义 YAML 的基准值参与首轮，搜索范围至少覆盖默认区间。
        lower, upper = min(base[name], minimum), max(base[name], maximum)
        settings[name] = trial.suggest_float(f"training.{name}", lower, upper, log=logarithmic and lower > 0)
    return settings


def suggest(trial, base):
    """trial 是 Optuna 的一次尝试；base 提供未激活分支的默认值。"""
    model = {**base, **FIXED_MODEL}
    if set(base) != set(CHOICES) | set(BOOLEANS) | set(RANGES) | set(FIXED_MODEL):
        raise ValueError("model 字段与搜索空间不一致，请同步字段后继续")
    for name in BOOLEANS:
        if name == "condition_relative_value_on_global" and not model["use_relative_value"]:
            model[name] = False
        else:
            model[name] = trial.suggest_categorical(name, [False, True])
    for name, values in CHOICES.items():
        mode = model["directional_attention_mode"]
        if (name == "directional_soft_activation" and mode != "soft") or (name == "directional_tolerance" and mode == "none"):
            continue
        model[name] = trial.suggest_categorical(name, values)
    for name, (minimum, maximum, logarithmic) in RANGES.items():
        if name != "directional_soft_strength" or model["directional_attention_mode"] == "soft":
            model[name] = trial.suggest_float(name, minimum, maximum, log=logarithmic)
    return model


def moment_rows(plants, samples, sign, scale):
    """plants 是验证逐株表；samples 为实测数据；sign、scale 固定 TZ 方向与单位。"""
    groups = defaultdict(list)
    for row in plants:
        groups[row["sample_id"]].append(row)
    results = []
    for key, group in groups.items():
        sample = samples[key]
        measurements = sample["measurements"]
        weights = np.array([float(row["predicted_plant_drag"]) for row in group])
        arms = np.array([float(row["y"]) for row in group]) * GRID_METRES
        if len(group) != len(sample["plants"]) or not np.isfinite(weights).all() or weights.min() < 0 or weights.sum() <= 0:
            raise ValueError(f"{key} 的逐株力无法归一化")
        # 只评价空间分配，用实测顺流力固定总量；未包含横向力矩贡献。
        predicted = -float(arms @ (weights / weights.sum())) * measurements["FX_0"]
        results.append((key, sign * scale * measurements["TZ"], predicted))
    return results


def pooled_r2(rows):
    """rows 每项为样本编号、实测和预测；合并验证样本后计算一次决定系数。"""
    target, predicted = np.array([row[1:] for row in rows], dtype=float).T
    denominator = ((target - target.mean()) ** 2).sum()
    if not np.isfinite([target, predicted]).all() or denominator == 0:
        raise ValueError("目标方差为零或存在非有限值，无法计算 R²")
    return float(1 - ((target - predicted) ** 2).sum() / denominator)


def eligible_indices(samples, audit_path, threshold):
    """按原 JSONL 顺序返回通过筛选的索引；audit_path 为逐轮审计，threshold 为最大对称差率（%）。"""
    rounds = defaultdict(dict)
    with audit_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["model_id"]), float(row["angle_deg"]), float(row["flow_speed_m_s"]))
            repeat = int(row["round"])
            if repeat in rounds[key]:
                raise ValueError(f"审计表中工况 {key} 的第 {repeat} 轮重复")
            rounds[key][repeat] = float(row["TZ"]) if row["TZ"] else None
    # 输入本来就应是已通过原始阻力筛选的 JSONL；缺轮和标签不符提示数据来源错误。
    kept = []
    for index, sample in enumerate(samples.values()):
        key = (sample["model_id"], sample["angle"], sample["flow_speed"])
        pair = rounds.get(key, {})
        if set(pair) != {1, 2} or any(value is None or not math.isfinite(value) for value in pair.values()):
            raise ValueError(f"工况 {key} 缺少两轮有效 TZ，不能核对数据来源")
        first, second = pair[1], pair[2]
        if not math.isclose((first + second) / 2, sample["measurements"]["TZ"], abs_tol=1e-12):
            raise ValueError(f"工况 {key} 的两轮 TZ 均值与数据集不符")
        # 两轮均为零时差率取零；等于阈值保留，不先四舍五入。
        magnitude = abs(first) + abs(second)
        difference = 200 * abs(first - second) / magnitude if magnitude else 0.0
        if difference <= threshold:
            kept.append(index)
    return np.asarray(kept, dtype=int)


def write_table(path, columns, rows):
    """path 为输出表，columns 为表头，rows 为按列顺序排列的数据行。"""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns)
    writer.writerows(rows)
    atomic_text(path, stream.getvalue(), encoding="utf-8-sig")


def export_search(root, study, config):
    """从 study 导出所有尝试与最佳配置；root 为独立搜索目录，config 为基础配置。"""
    trials = study.trials
    summary = []
    for item in trials:
        directory = root / "evaluations" / f"trial_{item.number:06d}"
        # 老版本已删除的逐折文件不能从数据库恢复，报告明确留空，不伪造路径。
        relative = str(directory.relative_to(root)) if directory.is_dir() else None
        record = dict(trial=item.number, state=item.state.name, validation_r2=item.value,
                      evaluation_dir=relative, params=item.params, details=item.user_attrs)
        atomic_json(root / "trials" / f"trial_{item.number:06d}.json", record)
        summary.append((item.number, item.state.name, item.value, relative, json.dumps(item.params)))
    write_table(root / "trials.csv", ("trial", "state", "validation_r2", "evaluation_dir", "params"), summary)
    completed = [item for item in trials if item.state.name == "COMPLETE"]
    if not completed:
        return
    best = study.best_trial
    snapshot = dict(config, model=best.user_attrs["model"], training=best.user_attrs["training"])
    atomic_text(root / "best_config.yaml", yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False))
    best_record = dict(trial=best.number, validation_r2=best.value, model=snapshot["model"], training=snapshot["training"],
                       evaluation_dir=next(row[3] for row in summary if row[0] == best.number))
    for filename in ("best.json", "best_so_far.json"):
        atomic_json(root / filename, best_record)
    # 本搜索只有一个目标，因此画逐次成绩与历史最高值，而非双目标 Pareto 图。
    figure = Figure()
    axis = figure.subplots()
    numbers = [item.number for item in completed]
    scores = [item.value for item in completed]
    axis.scatter(numbers, scores, label="Trial")
    axis.step(numbers, np.maximum.accumulate(scores), where="post", label="Best so far")
    axis.set(xlabel="Trial", ylabel="Pooled validation R²")
    axis.legend()
    figure.savefig(root / "search_progress.png")


def main():
    """解析输入和预算；默认持续运行；相同参数重新启动时继续同一搜索。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="训练基础 YAML")
    parser.add_argument("--round-audit", type=Path, default=ROUND_AUDIT, help="含两轮 TZ 的审计 CSV")
    parser.add_argument("--max-tz-difference", type=float, default=MAX_TZ_DIFFERENCE_PERCENT, help="保留的最大两轮 TZ 对称差率（%），含边界")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="独立搜索目录")
    parser.add_argument("--keep-checkpoints", action=argparse.BooleanOptionalAction, default=KEEP_CHECKPOINTS,
                        help="额外保留每折 best.pt 和 last.pt；表、配置与曲线始终保留")
    parser.add_argument("--max-trials", type=int, default=UNLIMITED, help="本次追加尝试数，0 为持续运行")
    parser.add_argument("--epochs", type=int, help="覆盖每折训练轮数上限，默认沿用 YAML")
    parser.add_argument("--folds", type=int, help="内部评估折数，默认沿用 YAML")
    parser.add_argument("--tz-sign", type=int, choices=(-1, 1), default=TZ_SIGN, help="固定传感器方向，不参与搜索")
    parser.add_argument("--tz-scale", type=float, default=TZ_SCALE, help="TZ 转换成 N·m 的正比例系数")
    args = parser.parse_args()
    if not 0 <= args.max_tz_difference <= 200:
        parser.error("TZ 对称差率门槛必须在 0 至 200 之间")
    if args.max_trials < 0 or not math.isfinite(args.tz_scale) or args.tz_scale <= 0 or (args.epochs is not None and args.epochs < 1):
        parser.error("尝试数不能为负、轮数与 TZ 换算系数必须为正")
    config = load_config(args.config)
    config["model"].update(FIXED_MODEL)
    _resolve_config_paths(config)
    if args.epochs is not None:
        config["training"]["max_epochs"] = args.epochs
    data = Path(config["data"]["dataset_path"])
    physics = Path(config["data"]["physics_config_path"])
    samples = {row["sample_id"]: row for row in map(json.loads, data.read_text(encoding="utf-8-sig").splitlines())}
    seed = config["seed"]
    folds = args.folds if args.folds is not None else config["cross_validation"]["n_splits"]
    # 先隔离最终测试集；剩余样本交叉验证，每折再用独立子集按阻力早停。
    # 保留原始索引，使训练、早停、评分和最终留出的索引均对应同一份 HydroDataset。
    kept = eligible_indices(samples, args.round_audit, args.max_tz_difference)
    indices = np.random.default_rng(seed).permutation(kept)
    boundary = max(1, round(len(indices) * HOLDOUT_FRACTION))
    development = indices[boundary:]
    if len(development) < folds:
        raise ValueError("筛选后可用于内部交叉验证的样本数不足")
    print(f"TZ 重复性筛选：{len(samples)} → {len(kept)}；调参 {len(development)}，最终留出 {boundary}", flush=True)
    splits = [GroupSplit(part.fold, development[part.train_indices], development[part.validation_indices], development[part.test_indices])
              for part in build_cross_validation_splits(split_mode="sample", n_samples=len(development), n_splits=folds,
                    validation_fraction=config["cross_validation"]["validation_fraction"], seed=seed)]
    ids = list(samples)
    datasets = {}
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    optuna = require_optuna()
    # 清单防止不同几何、坐标符号、训练预算或搜索空间的成绩混入同一数据库。
    identity = json.loads(json.dumps(dict(config=config, folds=folds, study=STUDY, choices=CHOICES, ranges=RANGES,
        booleans=BOOLEANS, training_choices=training_choices(config["training"]), training_ranges=TRAINING_RANGES,
        sign=args.tz_sign, scale=args.tz_scale, spacing=GRID_METRES,
        max_tz_difference_percent=args.max_tz_difference, eligible_ids=[ids[index] for index in kept],
        round_audit_hash=hashlib.sha256(args.round_audit.read_bytes()).hexdigest(),
        data_hash=hashlib.sha256(data.read_bytes()).hexdigest(), physics_hash=hashlib.sha256(physics.read_bytes()).hexdigest(),
        holdout_ids=[ids[index] for index in indices[:boundary]])))
    with search_lock(root):
        manifest = root / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("实验设置已改变，请选择新输出目录")
        atomic_json(manifest, identity)
        # 拆分只记录一次；最终留出样本不参与调参的训练、早停或评分。
        atomic_json(root / "splits.json", dict(holdout=identity["holdout_ids"], folds=[
            dict(fold=part.fold, train=[ids[index] for index in part.train_indices],
                 early_stop=[ids[index] for index in part.validation_indices],
                 score=[ids[index] for index in part.test_indices]) for part in splits]))
        study = optuna.create_study(study_name=STUDY, direction="maximize", load_if_exists=True,
                                    storage=f"sqlite:///{(root / 'study.sqlite3').as_posix()}")
        # 进程硬退出遗留的尝试不计分；已有完成结果继续参与采样。
        for stale in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
            study.tell(stale.number, state=optuna.trial.TrialState.FAIL)
        if not study.trials:
            # 首轮同时固定模型和训练参数，确保基准候选确实对应输入配置。
            baseline = {f"training.{name}": config["training"][name] for name in (*TRAINING_CHOICES, *TRAINING_RANGES)}
            study.enqueue_trial({**{key: value for key, value in config["model"].items() if key not in FIXED_MODEL}, **baseline})

        def objective(trial):
            """trial 指定网络结构；所有候选共享划分、训练随机种子及力矩标定。"""
            candidate = deepcopy(config)
            candidate["model"] = suggest(trial, config["model"])
            candidate["training"] = suggest_training(trial, config["training"])
            mode = candidate["model"]["predict_coefficient"]
            if mode not in datasets:
                datasets[mode] = HydroDataset(data, physical_config=physics, predict_coefficient=mode,
                                               negative_target_policy=config["data"]["negative_target_policy"])
            dataset = datasets[mode]
            if [sample["sample_id"] for sample in dataset] != ids:
                raise ValueError("数据集顺序或样本标识不一致")
            rows = []
            # 每折的损失历史、阻力预测及逐株分配直接写入稳定目录，中断不删除已完成折。
            directory = root / "evaluations" / f"trial_{trial.number:06d}"
            atomic_text(directory / "config.yaml", yaml.safe_dump(candidate, allow_unicode=True, sort_keys=False))
            for completed_folds, part in enumerate(splits, start=1):
                folder = directory / f"fold_{part.fold}"
                try:
                    evaluate_fold(candidate, dataset, part, "sample", folder, "test", args.keep_checkpoints, directory, export_plants=True)
                except torch.OutOfMemoryError as error:
                    raise optuna.TrialPruned("候选超出设备内存") from error
                with (folder / "plants.csv").open(encoding="utf-8-sig", newline="") as stream:
                    observed = moment_rows(csv.DictReader(stream), samples, args.tz_sign, args.tz_scale)
                if {row[0] for row in observed} != {ids[index] for index in part.test_indices}:
                    raise ValueError("内部验证样本编号未对齐")
                write_table(folder / "moment_predictions.csv", MOMENT_COLUMNS, observed)
                rows.extend(observed)
                atomic_json(directory / "progress.json", dict(completed_folds=completed_folds,
                                                             total_folds=len(splits), scored_samples=len(rows)))
            score = pooled_r2(rows)
            write_table(directory / "moment_predictions.csv", MOMENT_COLUMNS, rows)
            atomic_json(directory / "result.json", dict(validation_r2=score, validation_count=len(rows)))
            trial.set_user_attr("model", candidate["model"])
            trial.set_user_attr("training", candidate["training"])
            trial.set_user_attr("validation_count", len(rows))
            return score

        def export_best(study, trial):
            """每个完成的 trial 后导出当前最高 R² 和可用于项目训练的完整配置。"""
            export_search(root, study, config)

        export_search(root, study, config)
        study.optimize(objective, n_trials=args.max_trials or None, callbacks=[export_best], gc_after_trial=True)


if __name__ == "__main__":
    main()
