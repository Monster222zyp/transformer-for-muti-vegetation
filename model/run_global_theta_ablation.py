"""比较全局编码器使用共同转盘角 θ 与只使用流速两种架构。

在项目根目录运行 python -m model.run_global_theta_ablation，加 --dry-run 可预览划分。
仅流速模型去除所有全局角度通道，逐株角度、物理计算和原有位置注意力沿用同一配置。
comparison.csv 汇总每条样本仅出现一次的折外测试预测，差值方向为“仅流速减含 θ”。
仅流速权重可用本模块的 SpeedOnlyTransformer(**checkpoint["model_config"]) 重建。
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor, nn

# 命令行参数默认值和工况名称集中声明；训练超参数直接读取项目配置文件。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "model" / "configs" / "base.yaml"
DEFAULT_OUTPUT_DIR = None  # 省略时在 OUTPUT_PARENT 下按运行时间新建批次。
OUTPUT_PARENT = PROJECT_ROOT.parent / "global_theta_ablation"
DEFAULT_DRY_RUN = False
SPLIT_MODES = ("sample", "plant_count")
WITH_THETA = "with_theta"
WITHOUT_THETA = "without_theta"
METRICS = ("MAPE_D", "RMSE_D", "MAE_D", "sMAPE_D", "R2")
SPEED_INPUT_DIM = 1  # 共用数据管道的第一列是标准化流速，其余列编码角度。

# 允许从项目根目录按模块运行，也允许直接运行这个脚本文件。
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from model import train
from model.hydro.data import HydroDataset
from model.hydro.physics import load_physical_config
from model.models.global_encoder import GlobalEncoder
from model.models.model import HydroTransformer, HydroTransformerConfig
from model.training.config import load_config, save_config_snapshot
from model.training.split_manifest import make_split_manifest, manifest_fingerprint


@dataclass(frozen=True)
class SpeedOnlyConfig(HydroTransformerConfig):
    """记录实际全局输入宽度，以及配对基线的宽度，用于保存并恢复模型。"""

    global_input_dim: int = SPEED_INPUT_DIM
    paired_global_input_dim: int = HydroTransformerConfig.global_input_dim


class SpeedOnlyGlobalEncoder(nn.Module):
    """从项目的公共输入中选出标准化流速，用单输入网络生成全局条件向量。"""

    def __init__(self, original: GlobalEncoder) -> None:
        """original 是按相同随机种子初始化的原全局编码器，提供配对实验的共有权重。"""
        super().__init__()
        self.network = original.network
        first_layer = self.network[0]

        # 新首层只保留流速这一列及原偏置。创建新层后恢复随机状态，后续训练仍可配对。
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            speed_layer = nn.Linear(SPEED_INPUT_DIM, first_layer.out_features)
            speed_layer.weight.copy_(first_layer.weight[:, :SPEED_INPUT_DIM])
            speed_layer.bias.copy_(first_layer.bias)
        self.network[0] = speed_layer

    def forward(self, global_features: Tensor) -> Tensor:
        """global_features 是训练器提供的批量全局特征；仅将流速切片送入网络。"""
        return self.network(global_features[:, :SPEED_INPUT_DIM])


class SpeedOnlyTransformer(HydroTransformer):
    """沿用原训练和预测接口，使全局条件向量仅由流速决定。"""

    def __init__(self, *, global_input_dim: int = SPEED_INPUT_DIM,
                 paired_global_input_dim: int = HydroTransformerConfig.global_input_dim, **model_config):
        """global_input_dim 为实验组实际输入数，paired_global_input_dim 为基线输入数。

        model_config 包含同一 YAML 中其余模型设置，例如层数、宽度及逐株编码器设置。
        """
        if global_input_dim != SPEED_INPUT_DIM:
            raise ValueError("仅流速架构要求 global_input_dim=1。")

        # 先按基线的原始宽度初始化整个模型，让其余各层取得与基线完全相同的初始权重。
        super().__init__(global_input_dim=paired_global_input_dim, **model_config)
        self.global_encoder = SpeedOnlyGlobalEncoder(self.global_encoder)

        # 原 forward 仅在配置宽度大于 3 时构造倍角；实际宽度为 1 时不会生成任何倍角。
        settings = asdict(self.config)
        settings["global_input_dim"] = SPEED_INPUT_DIM
        self.config = SpeedOnlyConfig(**settings, paired_global_input_dim=paired_global_input_dim)


def write_comparison(path: Path, results: dict) -> None:
    """path 是汇总表路径，results 保存已完成分组下两个架构各自的折外汇总指标。"""
    # 每行在相同划分内比较同一个指标；误差的负差值和 R2 的正差值表示仅输入流速时表现更好。
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("split_mode", "metric", WITH_THETA, WITHOUT_THETA, "without_theta_minus_with_theta"))
        for mode, pair in results.items():
            for metric in METRICS:
                with_theta, without_theta = pair[WITH_THETA][metric], pair[WITHOUT_THETA][metric]
                writer.writerow((mode, metric, with_theta, without_theta, without_theta - with_theta))


def main() -> None:
    """生成两个分组的公共划分，然后依次训练和评估四个工况。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="两种架构共用的训练 YAML。")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="本次新建的批次目录，默认按时间命名。")
    parser.add_argument("--dry-run", action="store_true", default=DEFAULT_DRY_RUN,
                        help="验证数据划分并显示四个工况，不训练、不写文件。")
    args = parser.parse_args()

    # 使用项目训练入口的配置补全和路径解释规则。仅本实验的分组、输出位置和架构有差异。
    config = load_config(args.config)
    train._resolve_config_paths(config)
    config["mode"] = "cv"
    data_config = config["data"]
    dataset_path = Path(data_config["dataset_path"])
    with dataset_path.open(encoding="utf-8-sig") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    manifest = make_split_manifest(dataset_path, records, SPLIT_MODES, config["cross_validation"], config["seed"])

    # 先展示每种划分的折数与数据量，让预览使用和正式训练相同的划分算法与输入。
    for mode, folds in manifest["splits"].items():
        print(f"{mode}：{WITH_THETA}（流速和共同角度）与 {WITHOUT_THETA}（仅流速）共用 {len(folds)} 折；"
              f"各折测试样本数为 {[len(f['test_indices']) for f in folds]}。")
    if args.dry_run:
        return

    # 整批只加载一次数据。镜像增强、标准化及早停继续由原训练代码逐折执行。
    predict_coefficient = config["model"]["predict_coefficient"]
    physics = load_physical_config(data_config["physics_config_path"]) if predict_coefficient else None
    config["resolved_physical_config"] = physics.to_dict() if physics is not None else None
    dataset = HydroDataset(dataset_path, negative_target_policy=data_config["negative_target_policy"],
                           physical_config=physics, predict_coefficient=predict_coefficient)

    # 仅向新目录写入，避免覆盖旧模型或此前的对比结果。
    root = (args.output_dir or OUTPUT_PARENT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    root.mkdir(parents=True, exist_ok=False)
    print(f"实验输出目录：{root}", flush=True)
    manifest_path = root / "shared_splits.json"
    save_config_snapshot(manifest, manifest_path)
    cv = config["cross_validation"]
    cv.update(split_manifest_path=str(manifest_path), split_manifest_fingerprint=manifest_fingerprint(manifest))

    results = {}
    for mode in SPLIT_MODES:
        # 从已保存的清单验证并读取每折索引。两个架构复用同一个划分对象。
        cv["split_mode"] = mode
        splits = train._prepare_cross_validation_splits(dataset, config)
        pair = {}
        for name, model_class in ((WITH_THETA, HydroTransformer), (WITHOUT_THETA, SpeedOnlyTransformer)):
            case = copy.deepcopy(config)
            case_dir = root / mode / name
            case["output"]["artifact_dir"] = str(case_dir)
            if name == WITHOUT_THETA:
                # 记录配对模型原来的输入宽度，以便从权重文件独立重建同一架构。
                case["model"]["paired_global_input_dim"] = case["model"]["global_input_dim"]
                case["model"]["global_input_dim"] = SPEED_INPUT_DIM
            save_config_snapshot(case, case_dir / "resolved_config.json")
            print(f"开始 {mode} / {name}", flush=True)

            # 原训练器通过 train.HydroTransformer 创建每折模型和全量重训模型。
            # 仅在本次调用中指定模型类，退出后恢复；每折的种子和所有训练步骤沿用项目实现。
            with patch.object(train, "HydroTransformer", model_class):
                train.run_cross_validation(dataset, case, case_dir, prepared_splits=splits)
            metrics = json.loads((case_dir / "cv_metrics.json").read_text(encoding="utf-8"))
            pair[name] = metrics["aggregate"]

        # 每完成一对便保存一次，第二种分组运行期间也可以查看第一种分组的结果。
        results[mode] = pair
        write_comparison(root / "comparison.csv", results)
    print(f"四个工况已完成，折外测试指标见 {root / 'comparison.csv'}。")


if __name__ == "__main__":
    main()
