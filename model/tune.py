"""独立、可恢复的 Transformer 超参数搜索：两种划分的 MAPE_D 等权优化。

运行 ``python -m model.tune`` 后持续搜索，直到 Ctrl+C；不调用正式 CV 入口，
不执行最终全量重训。恢复边界为已完成的 fold，当前未完成的 fold 从头训练。
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import inspect
import json
import math
import os
import random
import tempfile
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


# 所有可调整默认值集中在文件开头；命令行可覆盖运行设置，YAML 可覆盖搜索空间。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "model/configs/base.yaml"
DEFAULT_SEARCH_SPACE = PROJECT_ROOT / "model/configs/tuning.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output/hyperparameter_search"
DEFAULT_MAX_TRIALS = 0  # 0 表示无限搜索；正整数表示本次最多处理多少组，包含恢复组。
DEFAULT_MAX_EPOCHS = 150  # 每折的统一训练预算，不在试验中动态改变学习率计划。
DEFAULT_PATIENCE = 30  # 同一折的验证 loss 连续多少轮不改善时提前停止。
DEFAULT_RANDOM_FRACTION = 0.30  # 保留随机探索，减少搜索集中到局部区域的可能。
# 每套超参数都尝试这些训练种子；数据划分仍使用 base.yaml/--seed，不随这里变化。
# 每个 fold 实际使用 (training_seed + fold) % MAX_SEED，确保 NumPy 种子合法。
DEFAULT_TRAINING_SEEDS = (20261026, 20261027, 20261028)
DEFAULT_REFRESH_PARETO = False  # True/--refresh-pareto 只重画已有记录，不启动训练。
DEFAULT_STARTUP_TRIALS = 10  # TPE 积累多少组结果后开始利用历史分数。
DEFAULT_PRUNE_AFTER_PAIRS = 2  # 完成几对 sample/plant_count fold 后才允许剪枝。
DEFAULT_PRUNING = True
DEFAULT_KEEP_CHECKPOINTS = False  # 无限搜索默认只保留配置、指标、预测和训练历史。
DEFAULT_TEXT_ENCODING = "utf-8"
DEFAULT_SCORE_SPLIT = "test"  # 沿用正式 CV aggregate 的外层留出预测计算口径。
DEFAULT_FAILURE_DELAY = 1.0  # 一组训练失败后短暂等待，再尝试新组合，单位秒。
DEFAULT_INHERIT = None  # CLI 中为 None 的设置继承 base.yaml。
DEFAULT_INT_STEP = 1
DEFAULT_LOG_SAMPLING = False
DEFAULT_SPACE = {
    "model.d_model": {"type": "categorical", "choices": [64, 128, 256,512,1024]},
    "model.n_heads": {"type": "categorical", "choices": [4, 8,16]},
    "model.n_layers": {"type": "categorical", "choices": [1, 2, 3, 4,5,6,7,8]},
    "ffn_multiplier": {"type": "categorical", "choices": [1,2, 4,8,16]},
    "model.dropout": {"type": "float", "low": 0.0, "high": 0.75},
    "training.learning_rate": {"type": "float", "low": 3e-5, "high": 3e-3, "log": True},
    "training.weight_decay": {"type": "float", "low": 1e-6, "high": 3e-2, "log": True},
    "training.batch_size": {"type": "categorical", "choices": [16, 32, 64]},
}
SPLIT_MODES = ("sample", "plant_count")
SCORE_SPLITS = ("test", "validation")
# 旧版本保存整个脚本的摘要；这些历史版本使用当前项目原有的评分方式。
LEGACY_TUNE_HASHES = {
    "add4e188ec84a2dabb8b2950f1a11e8084ddae9ab3e01b849cd2f6e7079bc465",
    "e21beac135f8e77cd9b6f56f40f3cf579325c874067043d4eccc88b2555d5916",
    "a8e645f37040a1104d4bacc8cb5067c04fcacc653f64ff75c304bed998eb583a",
    "4dd2afaabf97fa526c0583d19288b7b52fecf252d8f41a9ca3f6583b06242fb0",
}
LEGACY_EVALUATION_HASH = "7542b2b832f3f22b9a4b8a3c3f6a7786078ce76c056caad5b3c1274cd1711ec8"
STUDY_NAME = "sample_plant_count_mape"
LEGACY_MANIFEST_KIND = "vegetation_hyperparameter_search_v1"
MANIFEST_KIND = "vegetation_hyperparameter_search_v2"
MANIFEST_FILE = "search_manifest.json"
DATABASE_FILE = "study.sqlite3"
SQLITE_TIMEOUT = 60
SEED_STRIDE = 104729  # 每次提议使用不同种子；重启后不会重放相同的采样序列。
MAX_SEED = 2**32
MAX_DUPLICATE_PROPOSALS = 1000
HASH_CHUNK_BYTES = 1024 * 1024
JSON_INDENT = 2
# 帕累托图使用独立的 Figure 与字体上下文，不改变主训练器的绘图配置。
PARETO_FILENAME = "pareto_front.png"
PARETO_FIGURE_SIZE = (8.2, 6.4)
PARETO_DPI = 180
PARETO_FONT_FAMILIES = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans")
PARETO_ALL_COLOR = "#8A939C"
PARETO_FRONT_COLOR = "#0072B2"
PARETO_ALL_SIZE = 25
PARETO_FRONT_SIZE = 58
PARETO_POINT_ALPHA = 0.55
PARETO_GRID_ALPHA = 0.20
PARETO_ANNOTATION_LIMIT = 16
PARETO_ANNOTATION_SIZE = 8
PARETO_ANNOTATION_OFFSET = (5, 5)
PARETO_TITLE = "帕累托前沿：所有完整的参数与种子结果"
PARETO_XLABEL = "sample 划分的 MAPE_D (%)"
PARETO_YLABEL = "plant_count 划分的 MAPE_D (%)"
PARETO_ALL_LABEL = "所有完整种子结果"
PARETO_FRONT_LABEL = "非支配解"
PARETO_EMPTY_NOTE = "等待某个种子完成两种划分的全部折"
TRAINING_SEARCH_KEYS = {"learning_rate", "weight_decay", "batch_size", "gradient_clip"}
FIXED_MODEL_KEYS = {"predict_coefficient", "global_input_dim", "stiffness_reference_nm2"}
MODEL_POSITIVE_INTEGER_KEYS = {
    "d_model", "n_heads", "n_layers", "ffn_dim", "global_hidden_dim",
    "plant_encoder_hidden_dim", "relative_hidden_dim", "coefficient_hidden_dim",
}
CSV_COLUMNS = [
    "trial", "status", "sampling", "objective_mean_mape", "sample_mape",
    "plant_count_mape", "partial_sample_mape", "partial_plant_count_mape",
    "completed_pairs", "training_seconds", "resumes_trial", "started_at",
    "finished_at", "evaluation_dir", "error", "params_json",
    "best_seed", "completed_seeds", "training_seeds_json", "seed_results_json",
]


def require_optuna() -> Any:
    """返回 Optuna 模块；缺少依赖时说明安装命令，不改动用户环境。"""
    try:
        import optuna
    except ImportError as error:
        raise RuntimeError("请在训练环境安装调参依赖：python -m pip install -r model/requirements-tune.txt") from error
    return optuna


def canonical_json(value: Any) -> str:
    """把 value 转为稳定 JSON，供配置比较和摘要计算使用。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value: Any) -> str:
    """返回 value 的 SHA256 摘要，用于识别相同配置。"""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    """分块计算 path 文件的 SHA256，避免把整个数据集读进内存。"""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_text(path: Path, text: str, encoding: str = DEFAULT_TEXT_ENCODING) -> None:
    """原子替换 path 的文本内容；text 是完整文本，encoding 指定编码。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        # 临时文件与目标在同一目录；写完并刷新磁盘后才替换已有文件。
        with tempfile.NamedTemporaryFile(mode="w", encoding=encoding, newline="", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def json_safe(value: Any) -> Any:
    """递归把 value 中没有数学定义的 NaN/Inf 转成 JSON null。"""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path: Path, payload: Any) -> None:
    """将 payload 清理为标准 JSON，并原子写入 path。"""
    atomic_text(path, json.dumps(json_safe(payload), ensure_ascii=False, indent=JSON_INDENT, allow_nan=False))


def read_json(path: Path) -> Any:
    """读取 path 中的 JSON；文件缺失或损坏时抛出异常。"""
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def search_lock(root: Path) -> Iterator[None]:
    """独占 root 的搜索任务；进程被强制结束后操作系统会自动释放锁。"""
    with (root / ".tuning.lock").open("a+b") as handle:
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
            raise RuntimeError(f"已有调参进程使用此目录：{root}") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def validate_output_root(root: Path, main_artifacts: Path) -> None:
    """校验 root 是独立搜索目录，且不会混入 main_artifacts 正式训练产物。"""
    if root == PROJECT_ROOT or PROJECT_ROOT.is_relative_to(root):
        raise ValueError("输出目录不能是项目根目录或其祖先目录。")
    if root.is_relative_to(main_artifacts) or main_artifacts.is_relative_to(root):
        raise ValueError("调参目录与正式训练 artifact_dir 必须彼此独立。")
    if root.exists():
        if not root.is_dir() or root.is_symlink():
            raise ValueError("调参输出必须为普通目录。")
        contents = [item for item in root.iterdir() if item.name != ".tuning.lock"]
        if contents and (not (root / MANIFEST_FILE).is_file() or read_json(root / MANIFEST_FILE).get("kind") not in (MANIFEST_KIND, LEGACY_MANIFEST_KIND)):
            raise ValueError("输出目录已有其他文件；请为调参选择独立的 --output-dir。")
    root.mkdir(parents=True, exist_ok=True)


def validate_space(space: dict[str, Any]) -> None:
    """校验 space 的路径、类型与范围；防止改变数据契约或训练评估预算。"""
    from dataclasses import fields
    from model.models.model import HydroTransformerConfig

    model_keys = {field.name for field in fields(HydroTransformerConfig)} - FIXED_MODEL_KEYS
    if not isinstance(space, dict) or not space:
        raise ValueError("搜索空间必须是非空字典。")
    if "ffn_multiplier" in space and "model.ffn_dim" in space:
        raise ValueError("ffn_multiplier 与 model.ffn_dim 只能搜索其中一个。")
    for name, spec in space.items():
        # 只开放模型参数及少数训练超参数；折数、loss、标签处理和 epoch 预算固定。
        section, _, key = name.partition(".")
        valid_name = name == "ffn_multiplier" or (section == "model" and key in model_keys) or (section == "training" and key in TRAINING_SEARCH_KEYS)
        if not valid_name or not isinstance(spec, dict):
            raise ValueError(f"不支持的搜索参数或描述：{name}")
        kind = spec.get("type")
        allowed = {"type", "choices"} if kind == "categorical" else {"type", "low", "high", "log", "step"}
        if set(spec) - allowed:
            raise ValueError(f"{name} 存在未知搜索字段：{sorted(set(spec) - allowed)}")
        if kind == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices or any(not isinstance(value, (str, int, float, bool, type(None))) for value in choices):
                raise ValueError(f"{name}.choices 必须是非空标量列表。")
            if len({canonical_json(value) for value in choices}) != len(choices):
                raise ValueError(f"{name}.choices 不能重复。")
        elif kind in ("float", "int"):
            low, high = spec.get("low"), spec.get("high")
            if any(isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) for value in (low, high)) or low > high:
                raise ValueError(f"{name} 必须提供有限的 low <= high。")
            if not isinstance(spec.get("log", DEFAULT_LOG_SAMPLING), bool):
                raise ValueError(f"{name}.log 必须是布尔值。")
            if spec.get("log", DEFAULT_LOG_SAMPLING) and low <= 0:
                raise ValueError(f"{name} 的对数采样下界必须大于零。")
            step = spec.get("step", DEFAULT_INT_STEP)
            if kind == "int" and (any(not isinstance(value, int) for value in (low, high, step)) or isinstance(step, bool) or step < 1 or (spec.get("log", False) and step != 1)):
                raise ValueError(f"{name} 的整数边界/步长不合法。")
            if kind == "float" and "step" in spec:
                raise ValueError(f"{name} 的 float 搜索请使用连续范围，不填写 step。")
        else:
            raise ValueError(f"{name}.type 只能为 categorical、float 或 int。")


def suggest_parameters(trial: Any, space: dict[str, Any]) -> dict[str, Any]:
    """由 trial 按 space 抽取一组参数，Optuna 自动持久化每个抽样结果。"""
    parameters = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "categorical":
            parameters[name] = trial.suggest_categorical(name, spec["choices"])
        elif kind == "int":
            parameters[name] = trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", DEFAULT_INT_STEP), log=spec.get("log", DEFAULT_LOG_SAMPLING))
        else:
            parameters[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", DEFAULT_LOG_SAMPLING))
    return parameters


def candidate_config(base: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
    """把 parameters 应用到 base 的副本，并检查 Transformer 结构约束。"""
    config = copy.deepcopy(base)
    for name, value in parameters.items():
        if name != "ffn_multiplier":
            section, key = name.split(".")
            config[section][key] = value
    if "ffn_multiplier" in parameters:
        config["model"]["ffn_dim"] = config["model"]["d_model"] * parameters["ffn_multiplier"]
    model = config["model"]
    for name in MODEL_POSITIVE_INTEGER_KEYS & model.keys():
        if isinstance(model[name], bool) or not isinstance(model[name], int) or model[name] < 1:
            raise ValueError(f"model.{name} 必须为正整数。")
    if model["d_model"] % model["n_heads"] or (model["use_rope"] and (model["d_model"] // model["n_heads"]) % 4):
        raise ValueError("d_model/n_heads 必须为整数，开启 2D RoPE 时还必须能被 4 整除。")
    if not 0 <= model["dropout"] < 1:
        raise ValueError("dropout 必须在 [0, 1) 内。")
    training = config["training"]
    if not isinstance(training["batch_size"], int) or isinstance(training["batch_size"], bool) or training["batch_size"] < 1:
        raise ValueError("batch_size 必须为正整数。")
    for name in ("learning_rate", "gradient_clip"):
        if not math.isfinite(training[name]) or training[name] <= 0:
            raise ValueError(f"training.{name} 必须为有限正数。")
    if not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        raise ValueError("weight_decay 必须为非负有限数。")
    return config


def baseline_parameters(base: dict[str, Any], space: dict[str, Any]) -> dict[str, Any] | None:
    """返回搜索空间内的原配置参数；原配置不在范围内则不插入基线试验。"""
    parameters = {}
    for name, spec in space.items():
        if name == "ffn_multiplier":
            value = base["model"]["ffn_dim"] / base["model"]["d_model"]
        else:
            section, key = name.split(".")
            if key not in base[section]:
                return None
            value = base[section][key]
        if spec["type"] == "categorical":
            if value not in spec["choices"]:
                return None
            value = spec["choices"][spec["choices"].index(value)]
        elif not spec["low"] <= value <= spec["high"]:
            return None
        elif spec["type"] == "int" and (not float(value).is_integer() or (value - spec["low"]) % spec.get("step", DEFAULT_INT_STEP)):
            return None
        parameters[name] = value
    return parameters


def prepare_plan(arguments: argparse.Namespace) -> tuple[dict[str, Any], Any, dict[str, Any], dict[str, Any]]:
    """读取 arguments，加载一次数据，并建立固定划分与可恢复身份信息。"""
    import yaml
    from model.hydro.data import HydroDataset
    from model.train import _resolve_config_paths
    from model.training.config import load_config
    from model.training.splits import build_cross_validation_splits
    from model.training.trainer import resolve_device

    config = load_config(arguments.config)
    _resolve_config_paths(config)
    if arguments.data is not None:
        config["data"]["dataset_path"] = str(arguments.data.resolve())
    for name in ("max_epochs", "early_stopping_patience", "device", "num_workers"):
        value = getattr(arguments, name)
        if value is not None:
            config["training"][name] = value
    if arguments.seed is not None:
        config["seed"] = arguments.seed
    if arguments.n_splits is not None:
        config["cross_validation"]["n_splits"] = arguments.n_splits
    # 恢复粒度是 fold，不依赖主训练器的 last.pt；仅在折结束时写完整 last。
    config["training"]["checkpoint_interval_epochs"] = config["training"]["max_epochs"]
    resolve_device(str(config["training"]["device"]))
    space = copy.deepcopy(DEFAULT_SPACE)
    if arguments.search_space is not None:
        space = yaml.safe_load(arguments.search_space.read_text(encoding="utf-8"))
    validate_space(space)
    candidate_config(config, {})
    dataset = HydroDataset(config["data"]["dataset_path"], negative_target_policy=config["data"]["negative_target_policy"], physical_config=config["data"].get("physics_config_path"), predict_coefficient=config["model"]["predict_coefficient"])
    plant_counts = [int(dataset[index]["positions"].shape[0]) for index in range(len(dataset))]
    splits = {
        mode: build_cross_validation_splits(split_mode=mode, n_samples=len(dataset), plant_counts=plant_counts, n_splits=int(config["cross_validation"]["n_splits"]), validation_fraction=float(config["cross_validation"]["validation_fraction"]), seed=int(config["seed"]))
        for mode in SPLIT_MODES
    }
    split_plan = {
        mode: [{"fold": split.fold, "train": split.train_indices.tolist(), "validation": split.validation_indices.tolist(), "test": split.test_indices.tolist()} for split in folds]
        for mode, folds in splits.items()
    }
    # 记录训练源文件摘要，避免修改模型代码后不知情地混用旧分数。
    sources = [PROJECT_ROOT / "model/train.py"]
    for directory in ("hydro", "models", "training"):
        sources.extend(sorted((PROJECT_ROOT / "model" / directory).rglob("*.py")))
    identity = {
        "kind": MANIFEST_KIND, "model": config["model"], "training": config["training"],
        "data": config["data"], "dataset_sha256": file_digest(Path(config["data"]["dataset_path"])),
        "physical_sha256": file_digest(Path(config["data"]["physics_config_path"])) if config["model"]["predict_coefficient"] else None,
        "seed": config["seed"], "training_seeds": list(arguments.training_seeds),
        "space": space, "splits": split_plan,
        "score_split": arguments.score_split, "objective": "(sample.MAPE_D + plant_count.MAPE_D) / 2",
        "source_sha256": {str(path.relative_to(PROJECT_ROOT)): file_digest(path) for path in sources},
    }
    # 调度和默认搜索范围可独立调整，训练及计分实现继续参与身份校验。
    identity["source_sha256"][str(Path(__file__).relative_to(PROJECT_ROOT))] = evaluation_hash()
    return config, dataset, splits, identity


def evaluation_hash() -> str:
    """为影响参数解释、训练和评分的实现及常量计算稳定摘要。"""
    functions = (prepare_plan, candidate_config, prediction_statistics, aggregate_statistics,
                 evaluate_fold, evaluate_candidate)
    return digest([SPLIT_MODES, MAX_SEED, *(inspect.getsource(function) for function in functions)])


def expanded_distributions(old: dict, new: dict) -> dict:
    """比较 old 和 new 两份范围，返回包含全部旧取值的新 Optuna 分布。"""
    distributions = require_optuna().distributions
    if old.keys() != new.keys():
        raise ValueError("搜索参数名称变化，无法按原参数组合继承历史。")
    result = {}
    for name, spec in new.items():
        previous = old[name]
        kind = spec["type"]
        if previous["type"] != kind:
            raise ValueError(f"{name} 的参数类型发生变化。")
        if kind == "categorical":
            # 按实际取值重新编码，候选项重排后仍能正确解释原先的整数索引。
            choices = spec["choices"]
            if not set(map(canonical_json, previous["choices"])).issubset(map(canonical_json, choices)):
                raise ValueError(f"{name} 移除了旧候选值。")
            result[name] = distributions.CategoricalDistribution(choices)
        else:
            low, high = spec["low"], spec["high"]
            log = spec.get("log", DEFAULT_LOG_SAMPLING)
            if low > previous["low"] or high < previous["high"] or log != previous.get("log", DEFAULT_LOG_SAMPLING):
                raise ValueError(f"{name} 缩小了范围或改变了对数采样设置。")
            if kind == "int":
                # 新步长可以更细，但原整数网格的起点与间隔必须仍落在新网格上。
                step = spec.get("step", DEFAULT_INT_STEP)
                if (previous["low"] - low) % step or previous.get("step", DEFAULT_INT_STEP) % step:
                    raise ValueError(f"{name} 的新步长无法覆盖旧整数网格。")
                result[name] = distributions.IntDistribution(low, high, log=log, step=step)
            else:
                result[name] = distributions.FloatDistribution(low, high, log=log)
    return result


def ensure_manifest(root: Path, identity: dict[str, Any], storage: Any = DEFAULT_INHERIT) -> str:
    """在 root 核对 identity；扩展时在 storage 中复制历史并返回当前 study 名称。"""
    path = root / MANIFEST_FILE
    if not path.exists():
        atomic_json(path, identity)
        return STUDY_NAME
    existing = read_json(path)
    name = existing.pop("study_name", STUDY_NAME)
    if existing.get("kind") == LEGACY_MANIFEST_KIND:
        raise ValueError("此目录是旧版单种子搜索。多种子搜索请使用新 --output-dir。")

    # 仅将已知旧版本的全文件摘要转换为对应的评估实现摘要，其他源码仍逐一比较。
    sources = existing.get("source_sha256", {})
    key = str(Path("model") / "tune.py")
    if sources.get(key) in LEGACY_TUNE_HASHES:
        sources[key] = LEGACY_EVALUATION_HASH
    changed = {field for field in existing.keys() | identity.keys() if existing.get(field) != identity.get(field)}
    if changed - {"space"}:
        raise ValueError(f"搜索身份不一致，变化字段为 {sorted(changed)}。请恢复评估设置或指定新的 --output-dir。")
    if not changed:
        return name

    # 使用新 study 可以兼容 Optuna 对同名分类参数的限制。原 study 保留在同一个数据库中。
    distributions = expanded_distributions(existing["space"], identity["space"])
    optuna = require_optuna()
    previous = optuna.load_study(study_name=name, storage=storage)
    target = f"{STUDY_NAME}_{digest(identity['space'])}"
    # 每次扩展从原记录完整重建；只有全部复制成功后才原子切换入口。
    # 名称包含来源，候选顺序恢复为过去版本时也不会覆盖已有 study。
    target = f"{target}_{digest(name)}"
    if target in optuna.study.get_all_study_names(storage):
        optuna.delete_study(study_name=target, storage=storage)
    migrated = optuna.create_study(study_name=target, storage=storage, direction=previous.direction)
    for trial in previous.get_trials(deepcopy=True):
        # 保留编号顺序、状态、中间分数、种子及折记录；部分抽样只替换已经记录的参数分布。
        trial.distributions = {key: distributions[key] for key in trial.params}
        migrated.add_trial(trial)
    atomic_json(path, {**identity, "study_name": target})
    print(f"已扩展搜索范围并继承 {len(previous.trials)} 条试验记录。", flush=True)
    return target


def prediction_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """从 rows 的逐样本预测计算可合并的 MAPE 统计，沿用项目有效标签阈值。"""
    from model.training.metrics import DEFAULT_MAPE_THRESHOLD, compute_regression_metrics

    if not rows:
        raise ValueError("搜索评估集合为空。")
    targets = [float(row["target_drag"]) for row in rows]
    predictions = [float(row["predicted_drag"]) for row in rows]
    if not all(math.isfinite(value) for value in targets + predictions):
        raise ValueError("预测或标签包含 NaN/Inf，此组合不能用于排名。")
    errors = [abs((predicted - target) / target) * 100.0 for target, predicted in zip(targets, predictions) if target > DEFAULT_MAPE_THRESHOLD]
    return {"sample_count": len(rows), "mape_valid_count": len(errors), "mape_percentage_sum": math.fsum(errors), "metrics": json_safe(compute_regression_metrics(targets, predictions))}


def aggregate_statistics(folds: list[dict[str, Any]]) -> dict[str, Any]:
    """合并 folds 的误差和与有效样本数，避免对不同大小的折简单平均。"""
    count = sum(fold["mape_valid_count"] for fold in folds)
    sample_count = sum(fold["sample_count"] for fold in folds)
    total = math.fsum(fold["mape_percentage_sum"] for fold in folds)
    return {"MAPE_D": total / count if count else None, "MAPE_coverage": count / sample_count if sample_count else 0.0, "mape_valid_count": count, "sample_count": sample_count, "completed_folds": len(folds)}


def cleanup_checkpoints(folder: Path, evaluation_root: Path) -> None:
    """仅删除 evaluation_root 内 folder 的两个已知权重文件，保留结果和历史。"""
    for name in ("best.pt", "last.pt"):
        path = folder / name
        if not path.resolve().is_relative_to(evaluation_root.resolve()):
            raise ValueError("权重清理路径越过本次独立评估目录。")
        path.unlink(missing_ok=True)


def evaluate_fold(config: dict[str, Any], dataset: Any, split: Any, mode: str, folder: Path, score_split: str, keep_checkpoints: bool, evaluation_root: Path, *, export_plants: bool = False) -> dict[str, Any]:
    """训练一个 split 并返回指标；mode 为分组方式，folder 为独立产物目录。

    config 提供当前参数，dataset 为共享数据集；score_split 决定评价 validation/test。
    keep_checkpoints 控制是否保留权重；evaluation_root 限定清理文件的合法范围。
    """
    from model.hydro.data import collate_hydro_samples
    from model.train import _fit_training_relative_floor, _new_model
    from model.training.trainer import GlobalFeatureScaler, fit_with_early_stopping, predict_dataset, resolve_device

    started = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    model = None
    try:
        # scaler 和相对 loss 分母只拟合当前训练子集，不能读取评估标签。
        scaler = GlobalFeatureScaler.fit(dataset, split.train_indices)
        floor = _fit_training_relative_floor(dataset, split.train_indices, config["training"])
        seed = (int(config["seed"]) + split.fold) % MAX_SEED
        model = _new_model(config["model"], seed)
        fit = fit_with_early_stopping(model=model, dataset=dataset, train_indices=split.train_indices, validation_indices=split.validation_indices, collate_fn=collate_hydro_samples, settings=config["training"], scaler=scaler, artifact_dir=folder, model_config=config["model"], seed=seed, relative_floor=floor, checkpoint_metadata={"role": "hyperparameter_search", "split_mode": mode, "fold": split.fold}, progress_label=f"调参 {mode}/fold_{split.fold}")
        indices = split.test_indices if score_split == "test" else split.validation_indices
        prediction = predict_dataset(model, dataset, indices, collate_hydro_samples, int(config["training"]["batch_size"]), int(config["training"]["num_workers"]), scaler, resolve_device(str(config["training"]["device"])))
        result = prediction_statistics(prediction.predictions)
        result.update({"split_mode": mode, "fold": split.fold, "score_split": score_split, "evaluation_role": "search_evaluation", "training_seed": int(config["seed"]), "fold_seed": seed, "split_seed": config.get("tuning", {}).get("split_seed", config["seed"]), "best_epoch": fit.best_epoch, "best_validation_loss": fit.best_validation_loss, "training_seconds": time.monotonic() - started})
        # 保存总力预测即可复核 MAPE；无限搜索不重复导出体积更大的逐株系数表。
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(prediction.predictions[0]))
        writer.writeheader()
        writer.writerows(prediction.predictions)
        atomic_text(folder / "predictions.csv", buffer.getvalue(), encoding="utf-8-sig")
        # export_plants 仅在复现某个候选参数时开启；普通超参数搜索不额外占用磁盘。
        if export_plants:
            with (folder / "plants.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                plant_writer = csv.DictWriter(stream, fieldnames=list(prediction.plant_coefficients[0]))
                plant_writer.writeheader()
                plant_writer.writerows(prediction.plant_coefficients)
        atomic_json(folder / "result.json", result)
        return result
    finally:
        # 即使训练异常也释放当前模型；只清理独立搜索目录中的已知 checkpoint。
        if not keep_checkpoints:
            cleanup_checkpoints(folder, evaluation_root)
        del model
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_candidate(trial: Any, config: dict[str, Any], dataset: Any, splits: dict[str, Any], root: Path, arguments: argparse.Namespace) -> float:
    """评价一套超参数的所有种子，返回最佳种子的两项 MAPE_D 等权平均。

    参数：trial 是同一套超参数的 Optuna 记录；config 是基础配置；dataset 为共享数据；
    splits 是固定划分；root 为搜索目录；arguments 提供种子列表、剪枝和保存设置。
    先让所有种子完成同一对折，再判断是否剪枝，避免用第一个种子的表现淘汰其他种子。
    """
    import yaml

    signature = digest({"model": config["model"], "training": config["training"]})
    evaluation_root = root / "evaluations" / signature
    trial.set_user_attr("signature", signature)
    trial.set_user_attr("evaluation_dir", str(evaluation_root))
    trial.set_user_attr("training_seeds", list(arguments.training_seeds))
    snapshot = copy.deepcopy(config)
    snapshot["tuning"] = {"split_seed": config["seed"], "training_seeds": list(arguments.training_seeds)}
    atomic_text(evaluation_root / "config.yaml", yaml.safe_dump(snapshot, allow_unicode=True, sort_keys=False))
    results = {seed: {mode: [] for mode in SPLIT_MODES} for seed in arguments.training_seeds}
    seed_results: dict[str, dict[str, Any]] = {}
    pair_count = len(splits[SPLIT_MODES[0]])
    for pair_index in range(pair_count):
        for training_seed in arguments.training_seeds:
            seed_root = evaluation_root / f"seed_{training_seed}"
            seed_config = copy.deepcopy(config)
            seed_config["seed"] = training_seed
            seed_config["tuning"] = {"split_seed": config["seed"], "training_seed": training_seed}
            atomic_text(seed_root / "config.yaml", yaml.safe_dump(seed_config, allow_unicode=True, sort_keys=False))
            for mode in SPLIT_MODES:
                split = splits[mode][pair_index]
                folder = seed_root / mode / f"fold_{split.fold}"
                saved = folder / "result.json"
                if saved.exists():
                    result = read_json(saved)
                    if result.get("training_seed") != training_seed or result.get("fold_seed") != (training_seed + split.fold) % MAX_SEED or result.get("split_seed") != config["seed"]:
                        raise ValueError(f"缓存种子不一致，拒绝复用：{saved}")
                    if not arguments.keep_checkpoints:
                        cleanup_checkpoints(folder, evaluation_root)
                    print(f"复用已完成折：seed={training_seed}/{mode}/fold_{split.fold}", flush=True)
                else:
                    result = evaluate_fold(seed_config, dataset, split, mode, folder, arguments.score_split, arguments.keep_checkpoints, evaluation_root)
                    # 调度层再次绑定种子元数据，保证训练适配器和缓存使用同一契约。
                    result.update({"training_seed": training_seed, "fold_seed": (training_seed + split.fold) % MAX_SEED, "split_seed": config["seed"]})
                    atomic_json(saved, result)
                results[training_seed][mode].append(result)
                scores = {name: aggregate_statistics(results[training_seed][name]) for name in SPLIT_MODES}
                completed_pairs = min(len(results[training_seed][name]) for name in SPLIT_MODES)
                valid = all(scores[name]["MAPE_D"] is not None for name in SPLIT_MODES)
                objective = sum(scores[name]["MAPE_D"] for name in SPLIT_MODES) / len(SPLIT_MODES) if valid else None
                complete = completed_pairs == pair_count and objective is not None and math.isfinite(objective)
                record = {"training_seed": training_seed, "split_seed": config["seed"], "status": "COMPLETE" if complete else "RUNNING", "completed_pairs": completed_pairs, "partial_scores": scores, "partial_objective_mean_mape": objective, "training_seconds": sum(fold["training_seconds"] for folds in results[training_seed].values() for fold in folds), "evaluation_dir": str(seed_root), "config_path": str(seed_root / "config.yaml")}
                if complete:
                    record.update({"scores": scores, "objective_mean_mape": objective})
                seed_results[str(training_seed)] = record
                trial.set_user_attr("seed_results", seed_results)
                trial.set_user_attr("completed_seeds", sum(item["status"] == "COMPLETE" for item in seed_results.values()))
                trial.set_user_attr("training_seconds", sum(item["training_seconds"] for item in seed_results.values()))
                # 导出前就更新所有种子的共同进度，避免 CSV 比实际完成情况落后一折。
                common_pairs = min(len(results[seed][name]) for seed in arguments.training_seeds for name in SPLIT_MODES)
                trial.set_user_attr("completed_pairs", common_pairs)
                if common_pairs == pair_index + 1:
                    phase_records = [item for item in seed_results.values() if item["partial_objective_mean_mape"] is not None and math.isfinite(item["partial_objective_mean_mape"])]
                    if phase_records:
                        phase_best = min(phase_records, key=lambda item: item["partial_objective_mean_mape"])
                        trial.set_user_attr("partial_scores", phase_best["partial_scores"])
                        trial.set_user_attr("partial_best_seed", phase_best["training_seed"])
                atomic_json(seed_root / "progress.json", record)
                # 每完成一次单折训练即刷新前沿；尚未完成的种子只更新进度，不进入前沿。
                export_results(trial.study, root, arguments.space)
        candidates = [item for item in seed_results.values() if item["partial_objective_mean_mape"] is not None and math.isfinite(item["partial_objective_mean_mape"])]
        partial_best = min(candidates, key=lambda item: item["partial_objective_mean_mape"]) if candidates else None
        objective = partial_best["partial_objective_mean_mape"] if partial_best else None
        if partial_best is not None:
            trial.set_user_attr("partial_scores", partial_best["partial_scores"])
            trial.set_user_attr("partial_best_seed", partial_best["training_seed"])
        trial.set_user_attr("completed_pairs", pair_index + 1)
        atomic_json(evaluation_root / "progress.json", {"seed_results": seed_results, "objective": objective, "completed_pairs": pair_index + 1, "complete": pair_index + 1 == pair_count})
        # 所有种子处在同一折进度时，用其中最佳阶段总分剪枝；随机组仍完整评价。
        if objective is not None:
            trial.report(objective, step=pair_index)
            if arguments.pruning and trial.user_attrs.get("sampling") == "tpe" and pair_index + 1 >= arguments.prune_after_pairs and pair_index + 1 < pair_count and trial.should_prune():
                raise require_optuna().TrialPruned("两套协议的阶段 MAPE 表现较差，结束剩余折。")
    complete_results = [item for item in seed_results.values() if item["status"] == "COMPLETE"]
    if len(complete_results) != len(arguments.training_seeds):
        raise ValueError("至少一个种子没有两项有效的完整 MAPE，不能提交本套参数的总分。")
    best = min(complete_results, key=lambda item: item["objective_mean_mape"])
    trial.set_user_attr("best_seed", best["training_seed"])
    trial.set_user_attr("scores", best["scores"])
    return best["objective_mean_mape"]


def recover_interrupted(study: Any, space: dict[str, Any]) -> None:
    """将 study 中中断的 RUNNING 试验排队重试，已完成折由磁盘缓存恢复。"""
    optuna = require_optuna()
    trials = study.get_trials(deepcopy=False)
    queued = {trial.user_attrs.get("resumes_trial") for trial in trials if trial.state == optuna.trial.TrialState.WAITING}
    for trial in trials:
        if trial.state != optuna.trial.TrialState.RUNNING:
            continue
        # 先持久化重试队列，再结束旧记录；两步之间再次中断也不会丢失待恢复参数。
        if set(trial.params) == set(space) and trial.number not in queued:
            study.enqueue_trial(trial.params, user_attrs={"resumes_trial": trial.number, "sampling": trial.user_attrs.get("sampling", "recovered")})
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        print(f"恢复中断记录 trial={trial.number}：保留已完成折，排队重试未完成部分。", flush=True)


def completed_seed_points(study: Any, root: Path) -> list[dict[str, Any]]:
    """收集 study 中所有完整种子的双目标点，root 提供旧记录的划分种子。

    同一个参数、种子和分数在中断/恢复记录中可能重复，只保留一个解并记录全部来源。
    旧版 COMPLETE 记录按其清单种子解释；不把旧版部分试验当作完整解。
    """
    optuna = require_optuna()
    manifest = read_json(root / MANIFEST_FILE) if (root / MANIFEST_FILE).exists() else {}
    unique: dict[str, dict[str, Any]] = {}
    for trial in study.get_trials(deepcopy=False):
        records = list(trial.user_attrs.get("seed_results", {}).values())
        if not records and trial.state == optuna.trial.TrialState.COMPLETE and trial.user_attrs.get("scores"):
            folder = trial.user_attrs.get("evaluation_dir")
            records = [{"status": "COMPLETE", "training_seed": manifest.get("seed"), "scores": trial.user_attrs["scores"], "evaluation_dir": folder, "config_path": str(Path(folder) / "config.yaml") if folder else None, "legacy_single_seed": True}]
        for record in records:
            if record.get("status") != "COMPLETE":
                continue
            scores = record.get("scores", {})
            try:
                x = float(scores["sample"]["MAPE_D"])
                y = float(scores["plant_count"]["MAPE_D"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(x) or not math.isfinite(y):
                continue
            seed = record.get("training_seed")
            key = canonical_json({"params": trial.params, "seed": seed, "sample": x, "plant_count": y})
            point = {"trial": trial.number, "trial_numbers": [trial.number], "seed": seed, "sample_mape": x, "plant_count_mape": y, "objective_mean_mape": (x + y) / len(SPLIT_MODES), "scores": scores, "params": trial.params, "evaluation_dir": record.get("evaluation_dir"), "config_path": record.get("config_path"), "legacy_single_seed": record.get("legacy_single_seed", False)}
            if key in unique:
                old = unique[key]
                point["trial_numbers"] = sorted(set(old["trial_numbers"] + point["trial_numbers"]))
            unique[key] = point
    return sorted(unique.values(), key=lambda point: (point["trial"], -1 if point["seed"] is None else point["seed"]))


def pareto_front(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """返回 points 中同时最小化两项 MAPE 的所有非支配解，保留同坐标的不同解。

    支配要求两项都不更差且至少一项严格更好。按 x 分组并维护之前最小 y，
    时间复杂度主要来自排序，避免持续搜索后每次绘图都进行平方次数比较。
    """
    ordered = sorted(points, key=lambda point: (point["sample_mape"], point["plant_count_mape"]))
    front = []
    best_previous_y = math.inf
    index = 0
    while index < len(ordered):
        end = index + 1
        x = ordered[index]["sample_mape"]
        while end < len(ordered) and ordered[end]["sample_mape"] == x:
            end += 1
        group = ordered[index:end]
        group_min_y = group[0]["plant_count_mape"]
        if group_min_y < best_previous_y:
            front.extend(point for point in group if point["plant_count_mape"] == group_min_y)
        best_previous_y = min(best_previous_y, group_min_y)
        index = end
    return front


def write_pareto_plot(points: list[dict[str, Any]], front: list[dict[str, Any]], path: Path) -> None:
    """把全部 points 与非支配 front 画成散点图，原子替换 path 指定的 PNG。"""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    figure = None
    try:
        with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": list(PARETO_FONT_FAMILIES), "axes.unicode_minus": False}):
            figure, axes = plt.subplots(figsize=PARETO_FIGURE_SIZE)
            if points:
                axes.scatter([point["sample_mape"] for point in points], [point["plant_count_mape"] for point in points], s=PARETO_ALL_SIZE, c=PARETO_ALL_COLOR, alpha=PARETO_POINT_ALPHA, label=PARETO_ALL_LABEL)
                axes.scatter([point["sample_mape"] for point in front], [point["plant_count_mape"] for point in front], s=PARETO_FRONT_SIZE, c=PARETO_FRONT_COLOR, label=PARETO_FRONT_LABEL)
                if len(front) <= PARETO_ANNOTATION_LIMIT:
                    for point in front:
                        axes.annotate(f"T{point['trial']} / S{point['seed']}", (point["sample_mape"], point["plant_count_mape"]), xytext=PARETO_ANNOTATION_OFFSET, textcoords="offset points", fontsize=PARETO_ANNOTATION_SIZE)
                axes.legend()
            else:
                axes.text(0.5, 0.5, PARETO_EMPTY_NOTE, ha="center", va="center", transform=axes.transAxes)
            axes.set(title=PARETO_TITLE, xlabel=PARETO_XLABEL, ylabel=PARETO_YLABEL)
            axes.grid(alpha=PARETO_GRID_ALPHA)
            figure.tight_layout()
            # 同目录临时 PNG 写完后替换，避免中断时留下半张图片。
            with tempfile.NamedTemporaryFile(suffix=".png", dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
            figure.savefig(temporary, format="png", dpi=PARETO_DPI)
            temporary.replace(path)
    finally:
        if figure is not None:
            plt.close(figure)
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_pareto_outputs(study: Any, root: Path) -> None:
    """将 study 的所有完整种子前沿和旧有单目标当前最优一起输出到 root。"""
    optuna = require_optuna()
    trials = study.get_trials(deepcopy=False)
    completed = [trial for trial in trials if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None and math.isfinite(trial.value)]
    points = completed_seed_points(study, root)
    front = pareto_front(points)
    summary = {"updated_at": datetime.now(timezone.utc).isoformat(), "completed_trials": len(completed), "trial": None, "objective_mean_mape": None, "scores": None, "params": None, "config_path": None, "best_seed": None, "pareto_scope": "all_completed_parameter_seed_results", "evaluated_seed_count": len(points), "pareto_count": len(front), "pareto_front": front}
    if completed:
        best = min(completed, key=lambda trial: trial.value)
        best_record = best.user_attrs.get("seed_results", {}).get(str(best.user_attrs.get("best_seed")), {})
        folder = best.user_attrs.get("evaluation_dir")
        known_seed = best.user_attrs.get("best_seed", next((point["seed"] for point in points if best.number in point["trial_numbers"]), None))
        summary.update({"trial": best.number, "objective_mean_mape": best.value, "scores": best.user_attrs["scores"], "params": best.params, "config_path": best_record.get("config_path", str(Path(folder) / "config.yaml") if folder else None), "best_seed": known_seed, "seed_results": best.user_attrs.get("seed_results", {})})
    atomic_json(root / "best_so_far.json", summary)
    write_pareto_plot(points, front, root / PARETO_FILENAME)


def refresh_pareto(root: Path) -> None:
    """只读取 root 的数据库并更新报告，允许查看旧单种子记录，不迁移或改写试验。"""
    optuna = require_optuna()
    root = root.resolve()
    if not (root / MANIFEST_FILE).is_file() or not (root / DATABASE_FILE).is_file():
        raise ValueError(f"没有可以更新报告的搜索记录：{root}")
    with search_lock(root):
        storage = optuna.storages.RDBStorage(url=f"sqlite:///{(root / DATABASE_FILE).as_posix()}", engine_kwargs={"connect_args": {"timeout": SQLITE_TIMEOUT}})
        try:
            study = optuna.load_study(study_name=read_json(root / MANIFEST_FILE).get("study_name", STUDY_NAME), storage=storage)
            write_pareto_outputs(study, root)
        finally:
            storage.remove_session()
            storage.engine.dispose()


def export_results(study: Any, root: Path, space: dict[str, Any]) -> None:
    """从 study 原子导出全部试验 CSV 和当前最优 JSON；不把部分分数当完整分数。"""
    optuna = require_optuna()
    trials = study.get_trials(deepcopy=False)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS + sorted(space))
    writer.writeheader()
    for trial in trials:
        attrs = trial.user_attrs
        scores, partial = attrs.get("scores", {}), attrs.get("partial_scores", {})
        row = {
            "trial": trial.number, "status": "INTERRUPTED" if attrs.get("interrupted") else trial.state.name,
            "sampling": attrs.get("sampling"), "objective_mean_mape": trial.value if trial.state == optuna.trial.TrialState.COMPLETE else None,
            "sample_mape": scores.get("sample", {}).get("MAPE_D"), "plant_count_mape": scores.get("plant_count", {}).get("MAPE_D"),
            "partial_sample_mape": partial.get("sample", {}).get("MAPE_D"), "partial_plant_count_mape": partial.get("plant_count", {}).get("MAPE_D"),
            "completed_pairs": attrs.get("completed_pairs"), "training_seconds": attrs.get("training_seconds"),
            "resumes_trial": attrs.get("resumes_trial"), "started_at": str(trial.datetime_start or ""), "finished_at": str(trial.datetime_complete or ""),
            "evaluation_dir": attrs.get("evaluation_dir"), "error": attrs.get("error"), "params_json": canonical_json(trial.params),
            "best_seed": attrs.get("best_seed"), "completed_seeds": attrs.get("completed_seeds"),
            "training_seeds_json": canonical_json(attrs.get("training_seeds", [])), "seed_results_json": canonical_json(attrs.get("seed_results", {})),
            **{name: trial.params.get(name) for name in space},
        }
        writer.writerow(row)
        atomic_json(root / "trials" / f"trial_{trial.number:06d}.json", {**row, "params": trial.params, "details": attrs, "intermediate_values": trial.intermediate_values})
    atomic_text(root / "trials.csv", buffer.getvalue(), encoding="utf-8-sig")
    write_pareto_outputs(study, root)


def next_trial(study: Any, storage: Any, space: dict[str, Any], seed: int, arguments: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    """提议尚未评价的组合，返回 Optuna 试验对象与抽到的参数字典。

    参数：study 提供历史；storage 是共享数据库接口；space 定义搜索范围；
    seed 是基础随机种子；arguments 提供随机探索概率与 TPE 启动试验数。
    """
    optuna = require_optuna()
    for _ in range(MAX_DUPLICATE_PROPOSALS):
        previous = study.get_trials(deepcopy=False)
        sampler_seed = (seed + len(previous) * SEED_STRIDE) % MAX_SEED
        explore = random.Random(sampler_seed).random() < arguments.random_fraction
        sampler = optuna.samplers.RandomSampler(seed=sampler_seed) if explore else optuna.samplers.TPESampler(seed=sampler_seed, n_startup_trials=arguments.startup_trials)
        # 两种 sampler 共享同一个持久化 study，无须访问 Optuna 的私有状态。
        proposer = optuna.load_study(study_name=study.study_name, storage=storage, sampler=sampler, pruner=study.pruner)
        trial = proposer.ask()
        parameters = suggest_parameters(trial, space)
        if "sampling" not in trial.user_attrs:
            trial.set_user_attr("sampling", "random" if explore else "tpe")
        previous_params = {canonical_json(old.params) for old in previous if old.state.is_finished() and old.user_attrs.get("error_kind") != "interrupted"}
        if "resumes_trial" not in trial.user_attrs and canonical_json(parameters) in previous_params:
            trial.set_user_attr("error", "重复参数组合，未执行训练。")
            trial.set_user_attr("error_kind", "duplicate")
            proposer.tell(trial, state=optuna.trial.TrialState.PRUNED)
            continue
        return trial, parameters
    raise RuntimeError("连续提议重复组合；搜索空间可能已经耗尽，请扩大搜索空间。")


def run_search(arguments: argparse.Namespace) -> int:
    """按 arguments 持续执行搜索；Ctrl+C 返回成功并保留可恢复状态。"""
    optuna = require_optuna()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if arguments.refresh_pareto:
        refresh_pareto(arguments.output_dir)
        print(f"已更新帕累托报告和图片：{arguments.output_dir.resolve()}", flush=True)
        return 0
    config, dataset, splits, identity = prepare_plan(arguments)
    arguments.space = identity["space"]
    root = arguments.output_dir.resolve()
    validate_output_root(root, Path(config["output"]["artifact_dir"]).resolve())
    with search_lock(root):
        storage = optuna.storages.RDBStorage(url=f"sqlite:///{(root / DATABASE_FILE).as_posix()}", engine_kwargs={"connect_args": {"timeout": SQLITE_TIMEOUT}})
        name = ensure_manifest(root, identity, storage)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=arguments.startup_trials, n_warmup_steps=max(0, arguments.prune_after_pairs - 1))
        study = optuna.create_study(study_name=name, storage=storage, direction="minimize", load_if_exists=True, pruner=pruner)
        recover_interrupted(study, arguments.space)
        if not study.get_trials(deepcopy=False):
            baseline = baseline_parameters(config, arguments.space)
            if baseline is not None:
                study.enqueue_trial(baseline, user_attrs={"sampling": "baseline"})
        export_results(study, root, arguments.space)
        print(f"持续调参：每组种子={list(arguments.training_seeds)}，目标为其中最佳的 (sample.MAPE_D + plant_count.MAPE_D)/2；随机探索比例={arguments.random_fraction:.0%}；输出={root}；Ctrl+C 停止。", flush=True)
        handled = 0
        active = None
        try:
            while arguments.max_trials == 0 or handled < arguments.max_trials:
                active, parameters = next_trial(study, storage, arguments.space, int(config["seed"]), arguments)
                print(f"\n开始 trial={active.number}，策略={active.user_attrs['sampling']}，参数={canonical_json(parameters)}", flush=True)
                try:
                    candidate = candidate_config(config, parameters)
                    value = evaluate_candidate(active, candidate, dataset, splits, root, arguments)
                except optuna.TrialPruned as error:
                    active.set_user_attr("error", str(error))
                    study.tell(active, state=optuna.trial.TrialState.PRUNED)
                    print(f"trial={active.number} 已剪枝：{error}", flush=True)
                except Exception as error:
                    # 失败也保留参数、错误和已经完成的折；下一组继续探索其他组合。
                    active.set_user_attr("error", f"{type(error).__name__}: {error}")
                    active.set_user_attr("error_kind", "evaluation_failure")
                    atomic_text(root / "errors" / f"trial_{active.number:06d}.txt", traceback.format_exc())
                    study.tell(active, state=optuna.trial.TrialState.FAIL)
                    print(f"trial={active.number} 失败，已记录并继续：{error}", flush=True)
                    time.sleep(DEFAULT_FAILURE_DELAY)
                else:
                    study.tell(active, value)
                    print(f"trial={active.number} 完成：平均 MAPE_D={value:.6g}%；当前最优={study.best_value:.6g}%", flush=True)
                handled += 1
                active = None
                export_results(study, root, arguments.space)
        except KeyboardInterrupt:
            # Ctrl+C 也可能发生在 tell 已提交、active 尚未清空的极短窗口。
            # 仅对仍运行的记录写中断标记，避免改写一个已完成的试验。
            running_numbers = {trial.number for trial in study.get_trials(deepcopy=False) if trial.state == optuna.trial.TrialState.RUNNING}
            if active is not None and active.number in running_numbers:
                active.set_user_attr("interrupted", True)
                active.set_user_attr("error_kind", "interrupted")
            print("\n已停止；下次使用相同命令将复用已完成折，然后继续搜索新组合。", flush=True)
        finally:
            export_results(study, root, arguments.space)
            storage.remove_session()
    return 0


def parse_args(argv: list[str] | None = DEFAULT_INHERIT) -> argparse.Namespace:
    """解析 argv 命令行列表；None 表示读取终端参数，所有默认值来自文件开头。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="主模型基础 YAML 配置。")
    parser.add_argument("--search-space", type=Path, default=DEFAULT_SEARCH_SPACE, help="独立的搜索空间 YAML。")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="持久化搜索目录；同目录自动恢复。")
    parser.add_argument("--data", type=Path, default=DEFAULT_INHERIT, help="覆盖 JSONL 数据路径。")
    parser.add_argument("--max-trials", type=int, default=DEFAULT_MAX_TRIALS, help="本次最多处理的参数组数，0=无限。")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS, help="每折最大 epoch；恢复时保持一致。")
    parser.add_argument("--patience", dest="early_stopping_patience", type=int, default=DEFAULT_PATIENCE, help="验证 loss 无改善时的等待轮数。")
    parser.add_argument("--n-splits", type=int, default=DEFAULT_INHERIT, help="每种划分的折数，默认继承主配置。")
    parser.add_argument("--seed", type=int, default=DEFAULT_INHERIT, help="固定数据划分和参数搜索的种子，默认继承主配置。")
    parser.add_argument("--training-seeds", type=int, nargs="+", default=DEFAULT_TRAINING_SEEDS, help="每套参数都尝试的训练种子列表；默认值在 tune.py 顶部。")
    parser.add_argument("--refresh-pareto", action="store_true", default=DEFAULT_REFRESH_PARETO, help="只更新已有数据库的帕累托 JSON 和散点图，不训练、不修改试验。")
    parser.add_argument("--device", default=DEFAULT_INHERIT, help="训练设备，如 auto、cpu、cuda。")
    parser.add_argument("--num-workers", type=int, default=DEFAULT_INHERIT, help="数据加载进程数，默认继承主配置。")
    parser.add_argument("--random-fraction", type=float, default=DEFAULT_RANDOM_FRACTION, help="新提议中随机探索的概率，可在恢复时调整。")
    parser.add_argument("--startup-trials", type=int, default=DEFAULT_STARTUP_TRIALS, help="TPE/剪枝开始利用历史前的试验数量。")
    parser.add_argument("--prune-after-pairs", type=int, default=DEFAULT_PRUNE_AFTER_PAIRS, help="完成几对两种协议的折后允许剪枝。")
    parser.add_argument("--pruning", action=argparse.BooleanOptionalAction, default=DEFAULT_PRUNING, help="是否启用折间剪枝；随机探索组始终完整评估。")
    parser.add_argument("--keep-checkpoints", action=argparse.BooleanOptionalAction, default=DEFAULT_KEEP_CHECKPOINTS, help="保留每折权重；默认清理以节省磁盘。")
    parser.add_argument("--score-split", choices=SCORE_SPLITS, default=DEFAULT_SCORE_SPLIT, help="按原 CV 的 test 留出折或 validation 计算搜索分数。")
    arguments = parser.parse_args(argv)
    if arguments.max_trials < 0 or arguments.max_epochs < 1 or arguments.early_stopping_patience < 1:
        parser.error("max-trials 必须非负，max-epochs 和 patience 必须为正。")
    if not math.isfinite(arguments.random_fraction) or not 0 <= arguments.random_fraction <= 1:
        parser.error("random-fraction 必须在 [0, 1] 内。")
    if arguments.startup_trials < 1 or arguments.prune_after_pairs < 1:
        parser.error("startup-trials 和 prune-after-pairs 必须为正。")
    if len(set(arguments.training_seeds)) != len(arguments.training_seeds) or any(seed < 0 or seed >= MAX_SEED for seed in arguments.training_seeds):
        parser.error("training-seeds 不能重复，每个种子必须在 [0, 2**32) 内。")
    return arguments


def main(argv: list[str] | None = DEFAULT_INHERIT) -> int:
    """读取 argv 并启动独立搜索；提前配置错误直接退出，不创建无效训练记录。"""
    return run_search(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
