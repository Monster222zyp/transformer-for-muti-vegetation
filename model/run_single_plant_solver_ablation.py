"""批量运行单株水草求解器消融实验（seagrass_drag / LatentPhysicsPINN / LatentDragPhysics）。

固定 HydroTransformer 架构与全部训练超参数（强制 predict_coefficient=True、
shared_coefficient=False），在 sample 与 plant_count 两种 5 折交叉验证划分下共用
同一份切分清单，仅替换单株基准力求解器，自动输出：
- physics_configs/physical_<solver>.yaml（各求解器的独立固化物理配置）
- single_plant_solver_comparison.csv（数据集唯一 (EI, angle, U) 下的单株力对比诊断表）
- comparison.csv / comparison.md 及 artifacts/comparison_<metric>.png 双向对比图

示例（仓库根目录运行）：
    python -m model.run_single_plant_solver_ablation --dry-run
    python -m model.run_single_plant_solver_ablation
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import run_ablation as base_runner
from model.hydro.calculated_force import (
    CALCULATION_BACKEND,
    LATENT_DRAG_PHYSICS_BACKEND,
    LATENT_PHYSICS_PINN_BACKEND,
)
from model.hydro.physics import load_physical_config
from model.hydro.pinn_solvers import LATENT_DRAG_ARMS
from model.training.config import load_config
from model.training.split_manifest import make_split_manifest


# 所有默认路径、求解器矩阵与 CLI 默认参数集中声明。
DEFAULT_CONFIG_PATH = base_runner.DEFAULT_CONFIG_PATH
DEFAULT_OUTPUT_ROOT = REPO_ROOT.parent / "ablation_291_single_plant_solver"
DEFAULT_PINN_REPO = REPO_ROOT.parent / "PINN-seagras"
DEFAULT_PYTHON = base_runner.DEFAULT_PYTHON
DEFAULT_PINN_PYTHON = None
DEFAULT_DATA = None
DEFAULT_DEVICE = None
DEFAULT_MAX_EPOCHS = None
DEFAULT_BATCH_SIZE = None
DEFAULT_SEED = None
DEFAULT_N_SPLITS = None
DEFAULT_PINN_CHECKPOINT = None
DEFAULT_LATENT_DRAG_CHECKPOINT = None
DEFAULT_LATENT_DRAG_ARM = "angle_frozen"
DEFAULT_LATENT_DRAG_SEED = 7
DEFAULT_PINN_RESIDUAL_SCALE = 0.22
DEFAULT_PINN_TRAIN_EPOCHS = 2000
DEFAULT_PINN_TRAIN_SEED = 7
DEFAULT_PINN_VAL_RATIO = 0.21
DEFAULT_BLADE_COVERED_HEIGHT_M = None  # 省略时沿用 physical.yaml 的 cylinder_height_m。
DEFAULT_BLADE_SPACING_M = 0.0275
DEFAULT_DYNAMIC_VISCOSITY_PA_S = 0.001
DEFAULT_DRY_RUN = False
DEFAULT_SUMMARIZE_ONLY = False
DEFAULT_FAIL_FAST = False
DEFAULT_QUIET = False
DEFAULT_RERUN_COMPLETED = False
DEFAULT_TRAIN_PINN_IF_MISSING = False
DEFAULT_RETRAIN_PINN = False

SPLIT_MODES = base_runner.SPLIT_MODES
TRANSFORMER_ESTIMATOR = base_runner.TRANSFORMER_ESTIMATOR
SHARED_SPLITS_NAME = base_runner.SHARED_SPLITS_NAME
MANIFEST_NAME = base_runner.MANIFEST_NAME
CONFIG_NAME = base_runner.CONFIG_NAME
STATE_NAME = base_runner.STATE_NAME
LOG_NAME = base_runner.LOG_NAME
ARTIFACTS_NAME = base_runner.ARTIFACTS_NAME
PHYSICS_CONFIGS_DIR_NAME = "physics_configs"
SINGLE_PLANT_COMPARISON_NAME = "single_plant_solver_comparison.csv"
MANIFEST_KIND = "hydrotransformer_single_plant_solver_ablation_v1"

# 复用 run_ablation 无状态底层工具，不改动旧批次代码指纹。
timestamp = base_runner.timestamp
read_json = base_runner.read_json
write_json = base_runner.write_json
sha256 = base_runner.sha256
fingerprint = base_runner.fingerprint
batch_lock = base_runner.batch_lock
execute_training = base_runner.execute_training
finite_metric = base_runner.finite_metric

SOLVER_VARIANTS: tuple[str, ...] = (
    "seagrass_drag",
    "latent_physics_pinn",
    "latent_drag_physics",
)
SOLVER_BACKENDS: dict[str, str] = {
    "seagrass_drag": CALCULATION_BACKEND,
    "latent_physics_pinn": LATENT_PHYSICS_PINN_BACKEND,
    "latent_drag_physics": LATENT_DRAG_PHYSICS_BACKEND,
}
SOLVER_LABELS: dict[str, str] = {
    "seagrass_drag": "原差分求解器（seagrass_drag）",
    "latent_physics_pinn": "潜物理 PINN（LatentPhysicsPINN）",
    "latent_drag_physics": "几何精确梁闭合（LatentDragPhysics）",
}

# 单株求解器消融要求所有工况处于标准系数模式，禁止共享系数或直接力旁路。
FIXED_MODEL_SWITCHES: dict[str, bool] = {
    "predict_coefficient": True,
    "shared_coefficient": False,
}

CSV_COLUMNS = (
    "case_id",
    "split_mode",
    "solver",
    "backend",
    "checkpoint_path",
    "status",
    "MAPE_D",
    "R2",
    "MAPE_coverage",
    "MAE_D",
    "RMSE_D",
    "sMAPE_D",
    "best_MAPE_D_in_split",
    "best_R2_in_split",
    "fold_count",
    "elapsed_seconds",
    "exit_code",
    "artifacts_dir",
    "log_path",
    "error",
)


def normalize_solvers(solvers: Sequence[str] | None) -> tuple[str, ...]:
    """校验并去重 solver 列表，保留首次出现顺序。"""
    if solvers is None:
        return SOLVER_VARIANTS
    normalized: list[str] = []
    for item in solvers:
        key = str(item).strip()
        if key not in SOLVER_VARIANTS:
            raise ValueError(
                f"不支持的 solver={item!r}；可选值：{list(SOLVER_VARIANTS)}。"
            )
        if key not in normalized:
            normalized.append(key)
    if not normalized:
        raise ValueError("至少需要指定一个 solver。")
    return tuple(normalized)


def normalize_split_modes(split_modes: Sequence[str] | None) -> tuple[str, ...]:
    """校验并去重 split_mode 列表，仅允许 sample / plant_count。"""
    if split_modes is None:
        return SPLIT_MODES
    normalized: list[str] = []
    for item in split_modes:
        key = str(item).strip()
        if key not in SPLIT_MODES:
            raise ValueError(f"不支持的 split_mode={item!r}；可选值：{list(SPLIT_MODES)}。")
        if key not in normalized:
            normalized.append(key)
    if not normalized:
        raise ValueError("至少需要指定一个 split_mode。")
    return tuple(normalized)


def case_specs(
    solvers: Sequence[str] = SOLVER_VARIANTS,
    split_modes: Sequence[str] = SPLIT_MODES,
) -> list[dict[str, Any]]:
    """生成 split_modes × solvers 的独立工况清单。"""
    selected_solvers = normalize_solvers(solvers)
    selected_splits = normalize_split_modes(split_modes)
    return [
        {
            "case_id": f"{split}__solver_{solver}",
            "split_mode": split,
            "estimator": TRANSFORMER_ESTIMATOR,
            "solver": solver,
            "backend": SOLVER_BACKENDS[solver],
        }
        for split in selected_splits
        for solver in selected_solvers
    ]


def validate_output_root(root: Path) -> None:
    """确认 root 是独立空目录或本脚本已有批次，拒绝覆盖仓库或其他批次目录。"""
    if root == REPO_ROOT or REPO_ROOT.is_relative_to(root):
        raise ValueError("输出必须为独立子文件夹，不能使用仓库或其祖先目录本身。")
    if root.exists():
        if not root.is_dir() or root.is_symlink():
            raise ValueError(f"批次根目录必须为普通目录：{root}")
        entries = [path for path in root.iterdir() if path.name != ".batch.lock"]
        if entries and read_json(root / MANIFEST_NAME).get("kind") != MANIFEST_KIND:
            raise ValueError(f"输出目录非空且不是本脚本的批次，请另选 --output-dir：{root}")
    root.mkdir(parents=True, exist_ok=True)


def discover_latent_physics_pinn_checkpoint(
    pinn_repo: Path,
    *,
    target_residual_scale: float = DEFAULT_PINN_RESIDUAL_SCALE,
) -> Path:
    """在 PINN-seagras 仓库中自动定位全量训练的 residual_scale=0.22 权重文件。"""
    runs_dir = pinn_repo.expanduser().resolve() / "myproject" / "runs" / "pinn_drag"
    if not runs_dir.is_dir():
        raise FileNotFoundError(
            f"找不到 PINN-seagras 训练目录：{runs_dir}；"
            "请确认 --pinn-repo 指向已克隆的 PINN-seagras 仓库，或显式传入 --pinn-checkpoint。"
        )
    candidates: list[Path] = []
    for run_dir in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not run_dir.is_dir():
            continue
        model_path = run_dir / "model.pt"
        cfg_path = run_dir / "run_config.json"
        if not model_path.is_file() or not cfg_path.is_file():
            continue
        try:
            meta = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        run_args = meta.get("args", {})
        rs = run_args.get("residual_scale")
        excluded = run_args.get("exclude_configs")
        if (
            isinstance(rs, (int, float))
            and math.isclose(float(rs), target_residual_scale, rel_tol=0.0, abs_tol=1e-6)
            and not excluded
            and bool(run_args.get("beam_enabled"))
        ):
            candidates.append(model_path.resolve())
    if not candidates:
        raise FileNotFoundError(
            f"在 {runs_dir} 中未找到全量训练的 residual_scale={target_residual_scale:g} "
            "LatentPhysicsPINN 权重（model.pt）；可附加 --train-pinn-if-missing 自动用显卡训练，"
            "或通过 --pinn-checkpoint 指定权重路径。"
        )
    return candidates[0]


def discover_latent_drag_physics_checkpoint(
    pinn_repo: Path,
    *,
    arm: str = DEFAULT_LATENT_DRAG_ARM,
    seed: int = DEFAULT_LATENT_DRAG_SEED,
) -> Path:
    """在 PINN-seagras 仓库中自动定位 LatentDragPhysics follow-up 冻结权重。"""
    if arm not in LATENT_DRAG_ARMS:
        raise ValueError(f"不支持的 --latent-drag-arm={arm!r}；可选值：{list(LATENT_DRAG_ARMS)}。")
    ckpt = (
        pinn_repo.expanduser().resolve()
        / "myproject"
        / "experiment_results"
        / "latent_science_20261013_followup"
        / "formal_seed7_42_123_300"
        / f"seed_{seed}"
        / arm
        / "checkpoint.pt"
    )
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"找不到 LatentDragPhysics 权重文件：{ckpt}；"
            "请检查 --pinn-repo / --latent-drag-arm / --latent-drag-seed，或显式传入 --latent-drag-checkpoint。"
        )
    return ckpt.resolve()


def _resolve_pinn_training_python(explicit_python: Path | None) -> Path:
    """选择可用于训练 LatentPhysicsPINN（需含 h5py 与 torch）的 Python 解释器。"""
    if explicit_python is not None:
        resolved = explicit_python.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"指定的 --pinn-python 不存在：{resolved}")
        return resolved

    candidates = [
        Path(sys.executable).resolve(),
        Path(sys.executable).resolve().parents[2] / "envs" / "pinn-seagrass" / "python.exe",
        Path.home() / "miniconda3" / "envs" / "pinn-seagrass" / "python.exe",
        Path.home() / "anaconda3" / "envs" / "pinn-seagrass" / "python.exe",
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        probe = subprocess.run(
            [str(candidate), "-c", "import h5py, torch"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return candidate
    raise RuntimeError(
        "自动训练 LatentPhysicsPINN 需要安装 h5py 和 torch 的 Python 环境；"
        "请通过 --pinn-python 指定（例如 pinn-seagrass 环境的 python.exe）。"
    )


def train_latent_physics_pinn_checkpoint(
    pinn_repo: Path,
    pinn_python: Path | None = None,
    *,
    residual_scale: float = DEFAULT_PINN_RESIDUAL_SCALE,
    epochs: int = DEFAULT_PINN_TRAIN_EPOCHS,
    seed: int = DEFAULT_PINN_TRAIN_SEED,
    val_ratio: float = DEFAULT_PINN_VAL_RATIO,
) -> Path:
    """按 dual-protocol-rs022 Protocol B 配方在 GPU 上训练 LatentPhysicsPINN 权重。"""
    myproject = pinn_repo.expanduser().resolve() / "myproject"
    train_script = myproject / "train_latent_physics_pinn.py"
    runs_dir = myproject / "runs" / "pinn_drag"
    if not train_script.is_file():
        raise FileNotFoundError(f"找不到 PINN 训练脚本：{train_script}")
    python_exe = _resolve_pinn_training_python(pinn_python)
    before = set(runs_dir.glob("*__latent_physics")) if runs_dir.is_dir() else set()
    command = [
        str(python_exe),
        "-u",
        str(train_script),
        "--data", str(myproject / "data" / "pinn_training_data.mat"),
        "--synthetic-data", str(myproject / "data" / "pinn_training_data_synth.mat"),
        "--epochs", str(epochs),
        "--hidden", "256",
        "--depth", "5",
        "--lr", "0.0005",
        "--weight-decay", "0.0003",
        "--batch-size", "128",
        "--residual-scale", str(residual_scale),
        "--cd-log-range", "1.0",
        "--shielding-min", "0.25",
        "--shielding-max", "1.10",
        "--column-log-range", "0.05",
        "--beam-enabled",
        "--beam-n-fsi", "10",
        "--beam-n-quad", "32",
        "--e-param-embed", "64",
        "--lambda-pde-residual", "0.05",
        "--seed", str(seed),
        "--val-ratio", str(val_ratio),
    ]
    print(f"开始训练 LatentPhysicsPINN（rs={residual_scale:g}, epochs={epochs}）...", flush=True)
    subprocess.run(command, cwd=str(myproject), check=True)
    after = set(runs_dir.glob("*__latent_physics"))
    created = sorted(after - before, key=lambda p: p.name, reverse=True)
    if not created or not (created[0] / "model.pt").is_file():
        raise RuntimeError("LatentPhysicsPINN 训练结束，但未找到新生成的 model.pt。")
    return (created[0] / "model.pt").resolve()


def build_solver_physical_payload(
    base_physical: Mapping[str, Any],
    solver: str,
    *,
    checkpoint_path: Path | None,
    blade_covered_height_m: float,
    blade_spacing_m: float,
    dynamic_viscosity_pa_s: float,
) -> dict[str, Any]:
    """基于基准 physical.yaml 构造单个求解器的完整物理配置字典并立即校验。"""
    if solver == "seagrass_drag":
        return load_physical_config(base_physical).to_dict()
    if checkpoint_path is None:
        raise ValueError(f"求解器 {solver} 需要有效的权重路径。")
    payload = {
        "version": base_physical["version"],
        "drag_unit": base_physical["drag_unit"],
        "backend": SOLVER_BACKENDS[solver],
        "geometry": copy.deepcopy(base_physical["geometry"]),
        "material": copy.deepcopy(base_physical["material"]),
        "fluid": copy.deepcopy(base_physical["fluid"]),
        "drag": copy.deepcopy(base_physical["drag"]),
        "solver": {
            "checkpoint_path": str(checkpoint_path.expanduser().resolve()),
            "blade_covered_height_m": float(blade_covered_height_m),
            "blade_spacing_m": float(blade_spacing_m),
            "dynamic_viscosity_pa_s": float(dynamic_viscosity_pa_s),
        },
    }
    # 立即解析校验并计算 checkpoint_sha256，确保后续写入 YAML 的内容完整冻结。
    return load_physical_config(payload).to_dict()


def _resolve_solver_checkpoints(
    arguments: argparse.Namespace,
    solvers: Sequence[str],
) -> dict[str, Path | None]:
    resolved: dict[str, Path | None] = {}
    for solver in solvers:
        if solver == "seagrass_drag":
            resolved[solver] = None
        elif solver == "latent_physics_pinn":
            if arguments.retrain_pinn:
                resolved[solver] = train_latent_physics_pinn_checkpoint(
                    arguments.pinn_repo,
                    arguments.pinn_python,
                    residual_scale=arguments.pinn_residual_scale,
                    epochs=arguments.pinn_train_epochs,
                    seed=arguments.pinn_train_seed,
                    val_ratio=arguments.pinn_val_ratio,
                )
            elif arguments.pinn_checkpoint is not None:
                ckpt = arguments.pinn_checkpoint.expanduser().resolve()
                if not ckpt.is_file():
                    raise FileNotFoundError(f"指定的 --pinn-checkpoint 不存在：{ckpt}")
                resolved[solver] = ckpt
            else:
                try:
                    resolved[solver] = discover_latent_physics_pinn_checkpoint(
                        arguments.pinn_repo,
                        target_residual_scale=arguments.pinn_residual_scale,
                    )
                except FileNotFoundError:
                    if not arguments.train_pinn_if_missing:
                        raise
                    resolved[solver] = train_latent_physics_pinn_checkpoint(
                        arguments.pinn_repo,
                        arguments.pinn_python,
                        residual_scale=arguments.pinn_residual_scale,
                        epochs=arguments.pinn_train_epochs,
                        seed=arguments.pinn_train_seed,
                        val_ratio=arguments.pinn_val_ratio,
                    )
        elif solver == "latent_drag_physics":
            if arguments.latent_drag_checkpoint is not None:
                ckpt = arguments.latent_drag_checkpoint.expanduser().resolve()
                if not ckpt.is_file():
                    raise FileNotFoundError(f"指定的 --latent-drag-checkpoint 不存在：{ckpt}")
                resolved[solver] = ckpt
            else:
                resolved[solver] = discover_latent_drag_physics_checkpoint(
                    arguments.pinn_repo,
                    arm=arguments.latent_drag_arm,
                    seed=arguments.latent_drag_seed,
                )
    return resolved


def write_single_plant_comparison(
    root: Path,
    plan: dict[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> Path:
    """在训练前计算数据集全部唯一 (EI, angle, flow_speed) 的单株力并写出对比诊断表。"""
    solvers = tuple(plan["solvers"])
    physics_by_solver = {
        solver: load_physical_config(plan["solver_physical_configs"][solver])
        for solver in solvers
    }
    unique_conditions: set[tuple[float, float, float]] = set()
    for sample in records:
        speed = float(sample["flow_speed"])
        for plant in sample["plants"]:
            angle = float(plant["angle"])
            stiffness = float(plant.get("stiffness", 1.0))
            unique_conditions.add((stiffness, angle, speed))

    fieldnames = ["stiffness_nm2", "angle_deg", "flow_speed_m_s"]
    for solver in solvers:
        fieldnames.append(f"{solver}_n")
    if "seagrass_drag" in solvers:
        for solver in solvers:
            if solver != "seagrass_drag":
                fieldnames.append(f"{solver}_over_seagrass_drag")

    rows: list[dict[str, Any]] = []
    for stiffness, angle, speed in sorted(unique_conditions):
        row: dict[str, Any] = {
            "stiffness_nm2": stiffness,
            "angle_deg": angle,
            "flow_speed_m_s": speed,
        }
        forces: dict[str, float] = {}
        for solver in solvers:
            force = physics_by_solver[solver].single_drag_for_angle(angle, speed, stiffness=stiffness)
            if not math.isfinite(force) or (speed > 0.0 and force <= 0.0):
                raise ValueError(
                    f"求解器 {solver} 在 EI={stiffness}, angle={angle}, U={speed} 返回非法阻力 {force!r}。"
                )
            forces[solver] = force
            row[f"{solver}_n"] = force
        if "seagrass_drag" in forces:
            ref = forces["seagrass_drag"]
            for solver in solvers:
                if solver != "seagrass_drag":
                    row[f"{solver}_over_seagrass_drag"] = forces[solver] / ref if ref > 0.0 else float("nan")
        rows.append(row)

    csv_path = root / SINGLE_PLANT_COMPARISON_NAME
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)

    artifacts_dir = root / ARTIFACTS_NAME
    artifacts_dir.mkdir(exist_ok=True)
    (artifacts_dir / SINGLE_PLANT_COMPARISON_NAME).write_bytes(csv_path.read_bytes())
    return csv_path


def build_plan(arguments: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """读取基准 YAML 并应用 CLI 覆盖项，返回完整批次计划及已解析的数据集记录。"""
    solvers = normalize_solvers(arguments.solvers)
    split_modes = normalize_split_modes(arguments.split_modes)
    cases = case_specs(solvers, split_modes)

    config = load_config(arguments.config)
    config["mode"] = "cv"
    if arguments.data is not None:
        config["data"]["dataset_path"] = str(arguments.data.expanduser().resolve())
    for key in ("dataset_path", "physics_config_path"):
        raw_value = config["data"].get(key)
        if not isinstance(raw_value, str) or not raw_value.strip():
            raise ValueError(f"data.{key} 必须为非空文件路径，不能为 null 或空白字符串。")
        path = Path(raw_value).expanduser()
        config["data"][key] = str((path if path.is_absolute() else REPO_ROOT / path).resolve())

    for argument, key in (("device", "device"), ("max_epochs", "max_epochs"), ("batch_size", "batch_size")):
        value = getattr(arguments, argument)
        if value is not None:
            config["training"][key] = value
    if arguments.seed is not None:
        config["seed"] = arguments.seed
    if arguments.n_splits is not None:
        config["cross_validation"]["n_splits"] = arguments.n_splits
    config["output"]["artifact_dir"] = "<每个工况独立指定>"

    base_physical_path = Path(config["data"]["physics_config_path"])
    base_physical_dict = load_physical_config(base_physical_path).to_dict()
    covered_height = (
        float(arguments.blade_covered_height_m)
        if arguments.blade_covered_height_m is not None
        else float(base_physical_dict["geometry"]["cylinder_height_m"])
    )
    checkpoints = _resolve_solver_checkpoints(arguments, solvers)
    solver_physical_configs = {
        solver: build_solver_physical_payload(
            base_physical_dict,
            solver,
            checkpoint_path=checkpoints[solver],
            blade_covered_height_m=covered_height,
            blade_spacing_m=arguments.blade_spacing_m,
            dynamic_viscosity_pa_s=arguments.dynamic_viscosity_pa_s,
        )
        for solver in solvers
    }

    dataset = Path(config["data"]["dataset_path"])
    plant_counts: list[int] = []
    sample_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    with dataset.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                raise ValueError("JSONL 中存在空行。")
            sample = json.loads(line)
            if sample["sample_id"] in sample_ids or not sample["plants"]:
                raise ValueError("数据集存在重复 sample_id 或空植株列表。")
            sample_ids.add(sample["sample_id"])
            plant_counts.append(len(sample["plants"]))
            records.append(sample)

    folds = config["cross_validation"]["n_splits"]
    if isinstance(folds, bool) or not isinstance(folds, int) or not 2 <= folds <= len(set(plant_counts)):
        raise ValueError(f"n_splits 需为 2～不同植株根数组数；当前根数组数为 {len(set(plant_counts))}。")
    if not 0 < config["cross_validation"]["validation_fraction"] < 1:
        raise ValueError("validation_fraction 必须在 0 和 1 之间。")
    for key in ("max_epochs", "batch_size"):
        if isinstance(config["training"][key], bool) or not isinstance(config["training"][key], int) or config["training"][key] <= 0:
            raise ValueError(f"{key} 必须为正整数。")
    if not arguments.python.is_file():
        raise FileNotFoundError(f"Python 解释器不存在：{arguments.python}")

    shared_splits = make_split_manifest(dataset, records, split_modes, config["cross_validation"], int(config["seed"]))

    source_paths: list[Path] = [
        arguments.config.resolve(),
        dataset,
        base_physical_path,
        Path(__file__).resolve(),
        Path(base_runner.__file__).resolve(),
        REPO_ROOT / "model" / "train.py",
    ]
    for ckpt in checkpoints.values():
        if ckpt is not None:
            source_paths.append(ckpt)
    for directory in ("models", "training", "hydro"):
        source_paths.extend((REPO_ROOT / "model" / directory).rglob("*.py"))
    inputs = {str(path.resolve()): sha256(path) for path in sorted(set(source_paths))}
    identity = {
        "base_config": config,
        "solvers": list(solvers),
        "split_modes": list(split_modes),
        "solver_physical_configs": solver_physical_configs,
        "input_sha256": inputs,
        "cases": cases,
        "shared_splits": shared_splits,
        "python": str(arguments.python.resolve()),
    }
    plan = {
        "kind": MANIFEST_KIND,
        "created_at": timestamp(),
        "fingerprint": fingerprint(identity),
        **identity,
        "dataset_sample_count": len(plant_counts),
        "plant_counts": sorted(set(plant_counts)),
        "repository": str(REPO_ROOT),
    }
    return plan, records


def solver_physics_path(root: Path, solver: str) -> Path:
    """返回某求解器在当前批次内固化的 physical YAML 路径。"""
    return (root / PHYSICS_CONFIGS_DIR_NAME / f"physical_{solver}.yaml").resolve()


def case_config(plan: dict[str, Any], spec: dict[str, Any], root: Path) -> dict[str, Any]:
    """根据批次计划和单个工况定义生成完整 YAML 配置，仅替换 physics_config_path。"""
    config = copy.deepcopy(plan["base_config"])
    config["estimator"] = TRANSFORMER_ESTIMATOR
    config["model"].update(FIXED_MODEL_SWITCHES)
    config["data"]["physics_config_path"] = str(solver_physics_path(root, spec["solver"]))
    config["cross_validation"]["split_mode"] = spec["split_mode"]
    config["cross_validation"]["split_manifest_path"] = str((root / SHARED_SPLITS_NAME).resolve())
    config["cross_validation"]["split_manifest_fingerprint"] = fingerprint(plan["shared_splits"])
    config["output"]["artifact_dir"] = str((root / spec["case_id"] / ARTIFACTS_NAME).resolve())
    return config


def prepare_batch(
    root: Path,
    plan: dict[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """持久化批次清单、公共划分、各求解器物理 YAML、单株对比表与各工况配置。"""
    old = read_json(root / MANIFEST_NAME)
    if old:
        if old.get("fingerprint") != plan["fingerprint"]:
            raise ValueError("已有批次的数据、配置、权重或代码已改变；请使用新的 --output-dir。")
        plan = old
    else:
        write_json(root / MANIFEST_NAME, plan)

    shared_path = root / SHARED_SPLITS_NAME
    if shared_path.exists() and read_json(shared_path) != plan["shared_splits"]:
        raise ValueError("公共数据划分清单已改变，拒绝混用不同划分的实验结果。")
    if not shared_path.exists():
        write_json(shared_path, plan["shared_splits"])

    phys_dir = root / PHYSICS_CONFIGS_DIR_NAME
    phys_dir.mkdir(exist_ok=True)
    for solver in plan["solvers"]:
        phys_payload = plan["solver_physical_configs"][solver]
        phys_path = solver_physics_path(root, solver)
        if phys_path.exists():
            if yaml.safe_load(phys_path.read_text(encoding="utf-8")) != phys_payload:
                raise ValueError(f"求解器物理配置被改动，拒绝混入当前批次：{phys_path}")
        else:
            phys_path.write_text(
                f"# 自动生成的单株求解器消融物理配置：{solver} ({SOLVER_BACKENDS[solver]})\n"
                + yaml.safe_dump(phys_payload, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )

    for spec in plan["cases"]:
        directory = root / spec["case_id"]
        directory.mkdir(exist_ok=True)
        config = case_config(plan, spec, root)
        path = directory / CONFIG_NAME
        if path.exists():
            if yaml.safe_load(path.read_text(encoding="utf-8")) != config:
                raise ValueError(f"工况配置被改动，拒绝混入当前批次：{path}")
        else:
            path.write_text(
                f"# 自动生成的单株求解器消融工况：{spec['case_id']}\n"
                + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )

    write_single_plant_comparison(root, plan, records)
    return plan


def completed_metrics(root: Path, plan: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """核验某工况已完成全部折、全量重训且配置与清单完全一致，通过后返回 cv_metrics。"""
    directory = root / spec["case_id"]
    state = read_json(directory / STATE_NAME)
    expected = case_config(plan, spec, root)
    if (
        state.get("status") != "completed"
        or state.get("exit_code") != 0
        or state.get("config_fingerprint") != fingerprint(expected)
    ):
        return {}
    artifacts = directory / ARTIFACTS_NAME
    try:
        metrics = read_json(artifacts / "cv_metrics.json")
        resolved = read_json(artifacts / "resolved_config.json")
    except (OSError, ValueError):
        return {}
    checkpoint = artifacts / "final_model.pt"
    if not metrics.get("final_retraining_performed") or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        return {}
    if metrics.get("split_mode") != spec["split_mode"] or len(metrics.get("folds", [])) != expected["cross_validation"]["n_splits"]:
        return {}
    if resolved.get("model") != expected["model"] or resolved.get("seed") != expected["seed"]:
        return {}
    if resolved.get("cross_validation") != expected["cross_validation"] or resolved.get("data") != expected["data"]:
        return {}
    if resolved.get("training") != expected["training"] or resolved.get("output") != expected["output"] or resolved.get("mode") != "cv":
        return {}
    if resolved.get("estimator") != TRANSFORMER_ESTIMATOR:
        return {}
    aggregate = metrics.get("aggregate", {})
    if not isinstance(aggregate, dict) or not all(key in aggregate for key in ("MAPE_D", "R2", "MAPE_coverage", "RMSE_D")):
        return {}
    return metrics


def training_command(python: Path, root: Path, spec: dict[str, Any]) -> list[str]:
    """构造无 shell 拼接的 model.train 参数列表，兼容带空格路径。"""
    directory = root / spec["case_id"]
    return [
        str(python.resolve()),
        "-u",
        "-m",
        "model.train",
        "--mode",
        "cv",
        "--config",
        str(directory / CONFIG_NAME),
        "--artifact-dir",
        str(directory / ARTIFACTS_NAME),
    ]


def write_comparison(root: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    """原子写出 comparison.csv / comparison.md 并镜像到 artifacts 目录。"""
    rows: list[dict[str, Any]] = []
    for spec in plan["cases"]:
        directory = root / spec["case_id"]
        state = read_json(directory / STATE_NAME)
        metrics = completed_metrics(root, plan, spec)
        status = state.get("status", "prepared")
        if status == "completed" and not metrics:
            status = "incomplete"
        aggregate = metrics.get("aggregate", {})
        solver_cfg = plan["solver_physical_configs"][spec["solver"]]["solver"]
        rows.append(
            {
                "case_id": spec["case_id"],
                "split_mode": spec["split_mode"],
                "solver": spec["solver"],
                "backend": spec["backend"],
                "checkpoint_path": solver_cfg.get("checkpoint_path", ""),
                "status": status,
                **{
                    key: finite_metric(aggregate.get(key))
                    for key in ("MAPE_D", "R2", "MAPE_coverage", "MAE_D", "RMSE_D", "sMAPE_D")
                },
                "best_MAPE_D_in_split": False,
                "best_R2_in_split": False,
                "fold_count": len(metrics["folds"]) if metrics else None,
                "elapsed_seconds": state.get("elapsed_seconds"),
                "exit_code": state.get("exit_code"),
                "artifacts_dir": str(directory / ARTIFACTS_NAME),
                "log_path": str(directory / LOG_NAME),
                "error": state.get("error", ""),
            }
        )

    for split in dict.fromkeys(row["split_mode"] for row in rows):
        for metric, choose in (("MAPE_D", min), ("R2", max)):
            available = [
                row for row in rows
                if row["split_mode"] == split and row["status"] == "completed" and row[metric] is not None
            ]
            if available:
                best = choose(row[metric] for row in available)
                for row in available:
                    row[f"best_{metric}_in_split"] = row[metric] == best

    csv_path = root / "comparison.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)

    lines = [
        f"# {len(rows)} 工况单株求解器消融比较",
        "",
        "MAPE_D 单位为 %，越小越好；R² 越大越好。指标取 cv_metrics.json 的 aggregate。",
        "固定 HydroTransformer 架构与全部训练超参数（predict_coefficient=True、shared_coefficient=False），"
        "仅替换单株物理求解器，所有工况共用公共划分清单。",
        "",
        f"数据：{plan['base_config']['data']['dataset_path']}；样本 {plan['dataset_sample_count']}；"
        f"seed={plan['base_config']['seed']}；折数={plan['base_config']['cross_validation']['n_splits']}。",
        f"单株力预检对比见 [{SINGLE_PLANT_COMPARISON_NAME}]({SINGLE_PLANT_COMPARISON_NAME})。",
        "",
        "| 划分 | 单株求解器 | Backend | 状态 | MAPE_D (%) ↓ | RMSE_D (N) ↓ | MAE_D (N) ↓ | R² ↑ | 产物 |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        mape = "—" if row["MAPE_D"] is None else f"{row['MAPE_D']:.6f}"
        r2 = "—" if row["R2"] is None else f"{row['R2']:.6f}"
        if row["best_MAPE_D_in_split"]:
            mape = f"**{mape}**"
        if row["best_R2_in_split"]:
            r2 = f"**{r2}**"
        rmse = "—" if row["RMSE_D"] is None else f"{row['RMSE_D']:.6f}"
        mae = "—" if row["MAE_D"] is None else f"{row['MAE_D']:.6f}"
        label = SOLVER_LABELS.get(row["solver"], row["solver"])
        lines.append(
            f"| {row['split_mode']} | {label} | `{row['backend']}` | {row['status']} | "
            f"{mape} | {rmse} | {mae} | {r2} | [artifacts]({row['case_id']}/{ARTIFACTS_NAME}/) |"
        )

    markdown = root / "comparison.md"
    temporary = markdown.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(markdown)

    comparison_dir = root / ARTIFACTS_NAME
    comparison_dir.mkdir(exist_ok=True)
    (comparison_dir / "comparison.csv").write_bytes(csv_path.read_bytes())
    (comparison_dir / "comparison.md").write_text("\n".join(lines).replace("](", "](../") + "\n", encoding="utf-8")
    return rows


def write_comparison_plots(root: Path, rows: list[dict[str, Any]]) -> None:
    """为 root/artifacts 绘制 5 项指标的双向柱状图（左 sample，右 plant_count）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    destination = root / ARTIFACTS_NAME
    destination.mkdir(exist_ok=True)
    paired: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row["status"] != "completed" or row["split_mode"] not in SPLIT_MODES:
            continue
        paired.setdefault(row["solver"], {})[row["split_mode"]] = row

    ordered_keys = [solver for solver in SOLVER_VARIANTS if solver in paired]
    font_settings = {"font.sans-serif": list(base_runner.COMPARISON_FONT_FAMILIES), "axes.unicode_minus": False}
    with plt.rc_context(font_settings):
        for metric, title in base_runner.COMPARISON_METRICS:
            available = [
                (key, paired[key]) for key in ordered_keys
                if any(finite_metric(row.get(metric)) is not None for row in paired[key].values())
            ]
            if not available:
                continue
            values = [
                finite_metric(row.get(metric)) for _, pair in available for row in pair.values()
                if finite_metric(row.get(metric)) is not None
            ]
            minimum, maximum = min(values), max(values)
            baseline = 0.0
            if minimum < baseline:
                baseline = minimum - max(maximum - minimum, abs(minimum)) * base_runner.COMPARISON_NEGATIVE_MARGIN
            span = maximum - baseline or 1.0
            height = max(
                base_runner.COMPARISON_FIGURE_SIZE[1],
                len(available) * base_runner.COMPARISON_ROW_HEIGHT + base_runner.COMPARISON_VERTICAL_PADDING,
            )
            figure, axis = plt.subplots(figsize=(base_runner.COMPARISON_FIGURE_SIZE[0], height))
            try:
                for split, direction in (("sample", -1), ("plant_count", 1)):
                    for index, (_, pair) in enumerate(available):
                        value = finite_metric(pair.get(split, {}).get(metric))
                        if value is None:
                            axis.text(
                                direction * span * base_runner.COMPARISON_LABEL_OFFSET,
                                index,
                                "—",
                                ha="right" if direction < 0 else "left",
                                va="center",
                            )
                            continue
                        endpoint = direction * (value - baseline)
                        axis.barh(
                            index,
                            endpoint,
                            height=base_runner.COMPARISON_BAR_HEIGHT,
                            color=base_runner.COMPARISON_COLORS[split],
                        )
                        axis.annotate(
                            f"{value:.4g}",
                            xy=(endpoint, index),
                            xytext=(direction * base_runner.COMPARISON_VALUE_OFFSET_POINTS, 0),
                            textcoords="offset points",
                            ha="right" if direction < 0 else "left",
                            va="center",
                            fontsize=base_runner.COMPARISON_VALUE_FONT_SIZE,
                        )

                ticks = [
                    span * index / base_runner.COMPARISON_TICKS_PER_SIDE
                    for index in range(base_runner.COMPARISON_TICKS_PER_SIDE + 1)
                ]
                positions = [-value for value in reversed(ticks[1:])] + ticks
                axis.set_xticks(positions, labels=[f"{baseline + abs(value):.3g}" for value in positions])
                axis.set_xlim(-span * base_runner.COMPARISON_SIDE_PADDING, span * base_runner.COMPARISON_SIDE_PADDING)
                axis.set_yticks(
                    range(len(available)),
                    labels=[SOLVER_LABELS.get(key, key) for key, _ in available],
                )
                axis.invert_yaxis()
                axis.axvline(0.0, color="black", linewidth=1.1)
                if baseline < 0:
                    for position in (baseline, -baseline):
                        axis.axvline(position, color="grey", linestyle="--", linewidth=0.8)
                axis.set_title(f"single_plant_solver · {title}", pad=base_runner.COMPARISON_TITLE_PADDING)
                axis.set_xlabel(f"两侧使用相同刻度；中轴对应 {baseline:.3g}，柱端标注实际数值")
                axis.grid(axis="x", alpha=0.2)
                axis.set_axisbelow(True)
                axis.spines[["top", "right", "left"]].set_visible(False)
                legend_handles = [
                    Patch(
                        facecolor=base_runner.COMPARISON_COLORS[split],
                        label=f"{split}（{'左' if split == 'sample' else '右'}）",
                    )
                    for split in SPLIT_MODES
                ]
                axis.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False)
                figure.tight_layout()
                image_path = destination / f"comparison_{metric}.png"
                temporary = image_path.with_suffix(".png.tmp")
                figure.savefig(temporary, format="png", dpi=base_runner.COMPARISON_DPI)
                temporary.replace(image_path)
            finally:
                plt.close(figure)


def run_cases(root: Path, plan: dict[str, Any], arguments: argparse.Namespace) -> int:
    """按计划串行运行全部工况；默认跳过已完成工况，失败继续，返回 0 或 1。"""
    failed = False
    case_count = len(plan["cases"])
    for number, spec in enumerate(plan["cases"], start=1):
        directory = root / spec["case_id"]
        if not arguments.rerun_completed and completed_metrics(root, plan, spec):
            print(f"[{number}/{case_count}] 跳过已完成：{spec['case_id']}", flush=True)
            continue
        if read_json(root / SHARED_SPLITS_NAME) != plan["shared_splits"]:
            raise ValueError("批次执行期间公共划分清单发生改变，已停止。")
        for path, expected_hash in plan["input_sha256"].items():
            if sha256(Path(path)) != expected_hash:
                raise ValueError(f"批次执行期间输入或权重发生改变，已停止：{path}")

        previous = read_json(directory / STATE_NAME)
        state: dict[str, Any] = {
            "case_id": spec["case_id"],
            "status": "running",
            "started_at": timestamp(),
            "attempt": previous.get("attempt", 0) + 1,
            "config_fingerprint": fingerprint(case_config(plan, spec, root)),
        }
        write_json(directory / STATE_NAME, state)
        write_comparison(root, plan)
        started = time.monotonic()
        print(f"[{number}/{case_count}] 开始：{spec['case_id']}；日志：{directory / LOG_NAME}", flush=True)
        try:
            code = execute_training(training_command(arguments.python, root, spec), directory / LOG_NAME, arguments.quiet)
            state.update(status="completed" if code == 0 else "failed", exit_code=code)
            write_json(directory / STATE_NAME, state)
            if code != 0:
                raise RuntimeError(f"训练进程返回 {code}，请查看 training.log。")
            if not completed_metrics(root, plan, spec):
                raise RuntimeError("进程返回 0，但缺少匹配的完整 CV 指标、配置快照或全量重训模型。")
        except KeyboardInterrupt:
            state.update(status="interrupted", exit_code=130, error="用户中断当前训练；已完成工况保留。")
            raise
        except (OSError, ValueError, RuntimeError) as error:
            failed = True
            state.update(status="failed", error=str(error))
        finally:
            state.update(
                finished_at=timestamp(),
                elapsed_seconds=round(time.monotonic() - started, base_runner.ELAPSED_DECIMALS),
            )
            write_json(directory / STATE_NAME, state)
            write_comparison(root, plan)
        print(f"[{number}/{case_count}] {state['status']}：{spec['case_id']}", flush=True)
        if state["status"] == "failed" and arguments.fail_fast:
            break
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    """创建单株求解器消融 CLI 解析器。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="所有工况共用的基准 YAML")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="独立批次输出目录")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON, help="启动 HydroTransformer 训练的 Python")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="统一覆盖全部工况的数据集；省略沿用 YAML")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="统一覆盖 device，例如 cuda/cpu/auto")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS, help="统一覆盖最大 epoch 数")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="统一覆盖 batch size")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="全部工况共用的随机种子")
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS, help="统一覆盖交叉验证折数")
    parser.add_argument(
        "--solvers",
        nargs="+",
        default=list(SOLVER_VARIANTS),
        choices=list(SOLVER_VARIANTS),
        help="参与消融的单株求解器子集（默认三者全部运行）",
    )
    parser.add_argument(
        "--split-modes",
        nargs="+",
        default=list(SPLIT_MODES),
        choices=list(SPLIT_MODES),
        help="参与消融的数据划分方式（默认 sample 与 plant_count）",
    )
    parser.add_argument("--pinn-repo", type=Path, default=DEFAULT_PINN_REPO, help="已克隆的 PINN-seagras 仓库路径")
    parser.add_argument("--pinn-checkpoint", type=Path, default=DEFAULT_PINN_CHECKPOINT,
                        help="显式指定 LatentPhysicsPINN 的 model.pt；省略则从 --pinn-repo 自动查找 rs=0.22 权重")
    parser.add_argument("--latent-drag-checkpoint", type=Path, default=DEFAULT_LATENT_DRAG_CHECKPOINT,
                        help="显式指定 LatentDragPhysics 的 checkpoint.pt；省略则从 --pinn-repo 自动查找")
    parser.add_argument("--latent-drag-arm", default=DEFAULT_LATENT_DRAG_ARM, choices=list(LATENT_DRAG_ARMS),
                        help="自动定位 LatentDragPhysics 权重时选用的 arm（默认 angle_frozen）")
    parser.add_argument("--latent-drag-seed", type=int, default=DEFAULT_LATENT_DRAG_SEED,
                        help="自动定位 LatentDragPhysics 权重时选用的 seed（默认 7）")
    parser.add_argument("--pinn-python", type=Path, default=DEFAULT_PINN_PYTHON,
                        help="自动训练 LatentPhysicsPINN 时使用的 Python（需含 h5py 与 torch）")
    parser.add_argument("--pinn-residual-scale", type=float, default=DEFAULT_PINN_RESIDUAL_SCALE,
                        help="自动查找或重训 LatentPhysicsPINN 的 residual_scale（默认 0.22）")
    parser.add_argument("--pinn-train-epochs", type=int, default=DEFAULT_PINN_TRAIN_EPOCHS,
                        help="自动训练 LatentPhysicsPINN 的 epoch 数（默认 2000）")
    parser.add_argument("--pinn-train-seed", type=int, default=DEFAULT_PINN_TRAIN_SEED,
                        help="自动训练 LatentPhysicsPINN 的随机种子（默认 7）")
    parser.add_argument("--pinn-val-ratio", type=float, default=DEFAULT_PINN_VAL_RATIO,
                        help="自动训练 LatentPhysicsPINN 的验证集比例（默认 0.21）")
    parser.add_argument("--blade-covered-height-m", type=float, default=DEFAULT_BLADE_COVERED_HEIGHT_M,
                        help="传给 PINN 17 维输入的 H_soft（m）；省略则使用 physical.yaml 的 cylinder_height_m")
    parser.add_argument("--blade-spacing-m", type=float, default=DEFAULT_BLADE_SPACING_M,
                        help="传给 PINN 17 维输入的叶片间距 b（m，默认 0.0275）")
    parser.add_argument("--dynamic-viscosity-pa-s", type=float, default=DEFAULT_DYNAMIC_VISCOSITY_PA_S,
                        help="传给 PINN 计算 Re 的水动力黏度（Pa·s，默认 0.001）")
    pinn_train = parser.add_mutually_exclusive_group()
    pinn_train.add_argument("--train-pinn-if-missing", action="store_true", default=DEFAULT_TRAIN_PINN_IF_MISSING,
                            help="未找到 rs=0.22 权重时自动调用显卡训练 LatentPhysicsPINN")
    pinn_train.add_argument("--retrain-pinn", action="store_true", default=DEFAULT_RETRAIN_PINN,
                            help="忽略已有权重，先用显卡重新训练一份 LatentPhysicsPINN 权重")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=DEFAULT_DRY_RUN,
                      help="只生成计划、物理配置、单株力预检表与待运行比较表，不启动 Transformer 训练")
    mode.add_argument("--summarize-only", action="store_true", default=DEFAULT_SUMMARIZE_ONLY,
                      help="只从已有批次重建比较表和对比图，不训练")
    parser.add_argument("--fail-fast", action="store_true", default=DEFAULT_FAIL_FAST,
                        help="单个工况失败后立即停止；默认继续其他工况")
    parser.add_argument("--quiet", action="store_true", default=DEFAULT_QUIET,
                        help="只显示批次进度，完整训练日志仍写文件")
    parser.add_argument("--rerun-completed", action="store_true", default=DEFAULT_RERUN_COMPLETED,
                        help="完整重训已完成工况；训练入口会清理对应 artifacts，请谨慎使用")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口；argv 为参数列表，None 表示从命令行读取。"""
    arguments = build_parser().parse_args(argv)
    root = arguments.output_dir.expanduser().resolve()
    try:
        if arguments.summarize_only and not (root / MANIFEST_NAME).is_file():
            raise FileNotFoundError("批次不存在，不能仅汇总；请先生成计划或开始运行。")
        validate_output_root(root)
        with batch_lock(root):
            if arguments.summarize_only:
                plan = read_json(root / MANIFEST_NAME)
                rows = write_comparison(root, plan)
                if plan["base_config"]["baselines"]["write_plots"]:
                    write_comparison_plots(root, rows)
                print(f"已更新比较表：{root / 'comparison.csv'}")
                return 0
            plan, records = build_plan(arguments)
            plan = prepare_batch(root, plan, records)
            write_comparison(root, plan)
            print(
                f"批次目录：{root}\n样本：{plan['dataset_sample_count']}；{len(plan['cases'])} 工况"
                f"（solvers={plan['solvers']}，splits={plan['split_modes']}）；"
                f"每工况 {plan['base_config']['cross_validation']['n_splits']} 折及一次全量重训。\n"
                f"单株力预检表：{root / SINGLE_PLANT_COMPARISON_NAME}",
                flush=True,
            )
            if arguments.dry_run:
                for spec in plan["cases"]:
                    print(subprocess.list2cmdline(training_command(arguments.python, root, spec)))
                print("仅生成计划和配置，未启动训练；comparison.csv 的指标待训练后自动填写。")
                return 0
            code = run_cases(root, plan, arguments)
            rows = write_comparison(root, plan)
            if plan["base_config"]["baselines"]["write_plots"]:
                write_comparison_plots(root, rows)
            print(f"批次结束；比较表：{root / 'comparison.csv'}", flush=True)
            return code
    except KeyboardInterrupt:
        print("已停止当前工况；再次使用相同命令会跳过已完成工况，并重新完整训练未完成工况。", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"批量实验失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
