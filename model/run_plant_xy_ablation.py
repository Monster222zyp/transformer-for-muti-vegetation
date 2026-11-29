"""比较逐株编码器的三输入与五输入版本，分别按样本和株数做交叉验证。

在项目根目录运行 python -m model.run_plant_xy_ablation。加 --dry-run 可预览实际划分。
comparison.csv 中的差值统一为五输入减三输入，使用每条样本恰好一次的折外测试预测。
五输入权重可用本模块的 PlantXYTransformer(**checkpoint["model_config"]) 重建模型。
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor, nn

# 命令行默认值集中在这里。训练超参数统一从指定 YAML 读取。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "model" / "configs" / "base.yaml"
DEFAULT_OUTPUT_DIR = None  # 省略时，在以下目录下按启动时间创建一个独立批次。
OUTPUT_PARENT = PROJECT_ROOT.parent / "plant_xy_ablation"
DEFAULT_DRY_RUN = False
SPLIT_MODES = ("sample", "plant_count")
COORDINATE_DIM = 2
BASELINE = "baseline"
WITH_XY = "with_xy"
METRICS = ("MAPE_D", "RMSE_D", "MAE_D", "sMAPE_D", "R2")
DEFAULT_RETURN_ATTENTION = False

# 兼容直接运行脚本和 python -m 两种用法。
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from model import train
from model.hydro.data import HydroDataset
from model.hydro.physics import load_physical_config
from model.models.model import HydroTransformer, HydroTransformerConfig
from model.models.plant_encoder import PLANT_FEATURE_DIM
from model.training.config import load_config, save_config_snapshot
from model.training.split_manifest import make_split_manifest, manifest_fingerprint

XY_INPUT_DIM = PLANT_FEATURE_DIM + COORDINATE_DIM
# 原编码器只接收角度、刚度和掩码。通过当前前向调用的上下文，将同批坐标传给扩宽的首层。
# ContextVar 隔离嵌套调用和不同线程；退出 forward 后立即释放对该批张量的引用。
_CURRENT_XY: ContextVar[Tensor] = ContextVar("plant_encoder_xy")


@dataclass(frozen=True)
class PlantXYConfig(HydroTransformerConfig):
    """在权重文件的模型配置中显式记录逐株输入维度，区分两个架构。"""

    plant_input_dim: int = XY_INPUT_DIM


class PlantXYLinear(nn.Linear):
    """逐株编码器的首层。输入由原编码器的物理特征和同一株的坐标组成。"""

    def forward(self, physical_features: Tensor) -> Tensor:
        """physical_features 的形状为 [批大小, 株数, 3]，返回每株的首层输出。"""
        xy = _CURRENT_XY.get().to(dtype=physical_features.dtype)
        return super().forward(torch.cat((physical_features, xy), dim=-1))


class PlantXYTransformer(HydroTransformer):
    """复用原模型的编码、注意力及阻力预测流程，仅扩宽逐株编码器的第一层。"""

    def __init__(self, *, plant_input_dim: int = XY_INPUT_DIM, **model_config):
        """plant_input_dim 为逐株输入数，model_config 是原模型的所有配置项。"""
        super().__init__(**model_config)
        if self.config.shared_coefficient or plant_input_dim != XY_INPUT_DIM:
            raise ValueError("五输入实验要求启用逐株编码器，且 plant_input_dim 等于 5。")
        self.config = PlantXYConfig(**asdict(self.config), plant_input_dim=plant_input_dim)

        # 先按同一种子完整创建原模型，再扩展首层。复制原三列及偏置，新增两列从零学习。
        # 暂存并恢复 CPU 随机状态，避免新层初始化改变后续训练的随机序列。
        original = self.plant_encoder.network[0]
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            expanded = PlantXYLinear(plant_input_dim, original.out_features)
            expanded.weight.zero_()
            expanded.weight[:, :original.in_features].copy_(original.weight)
            expanded.bias.copy_(original.bias)
        self.plant_encoder.network[0] = expanded

    def forward(self, positions, single_drag, global_features, plant_mask,
                return_attention=DEFAULT_RETURN_ATTENTION, *, plant_angles=None, plant_stiffness=None):
        """positions 为每株二维坐标，plant_mask 标记真实植株，其余参数遵循原模型接口。"""
        # 填充用的虚拟植株坐标置零。原模型继续接收原始坐标并按已有规则计算位置注意力。
        token = _CURRENT_XY.set(positions.masked_fill(~plant_mask.unsqueeze(-1), 0))
        try:
            return super().forward(
                positions, single_drag, global_features, plant_mask, return_attention,
                plant_angles=plant_angles, plant_stiffness=plant_stiffness,
            )
        finally:
            _CURRENT_XY.reset(token)


def write_comparison(path: Path, results: dict) -> None:
    """path 是汇总表路径，results 保存已完成分组下两个架构各自的折外汇总指标。"""
    # 每行在相同划分内比较同一个指标；误差的负差值和 R2 的正差值表示五输入更好。
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("split_mode", "metric", BASELINE, WITH_XY, "with_xy_minus_baseline"))
        for mode, pair in results.items():
            for metric in METRICS:
                baseline, with_xy = pair[BASELINE][metric], pair[WITH_XY][metric]
                writer.writerow((mode, metric, baseline, with_xy, with_xy - baseline))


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
    if config["model"]["shared_coefficient"]:
        parser.error("shared_coefficient 必须为 false，共享系数模式会绕过逐株编码器。")
    data_config = config["data"]
    dataset_path = Path(data_config["dataset_path"])
    with dataset_path.open(encoding="utf-8-sig") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    manifest = make_split_manifest(dataset_path, records, SPLIT_MODES, config["cross_validation"], config["seed"])

    # 先展示每种划分的折数与数据量，让预览使用和正式训练相同的划分算法与输入。
    for mode, folds in manifest["splits"].items():
        print(f"{mode}：{BASELINE}（三输入）与 {WITH_XY}（五输入）共用 {len(folds)} 折；"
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
        for name, model_class in ((BASELINE, HydroTransformer), (WITH_XY, PlantXYTransformer)):
            case = copy.deepcopy(config)
            case_dir = root / mode / name
            case["output"]["artifact_dir"] = str(case_dir)
            if name == WITH_XY:
                case["model"]["plant_input_dim"] = XY_INPUT_DIM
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

