"""重放最佳参数的 sample 五折，以生成历史搜索未保存的逐株受力。"""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

from model.hydro.data import HydroDataset
from model.training.config import load_config
from model.training.splits import build_cross_validation_splits
from model.tune import evaluate_fold

ROOT = Path(__file__).resolve().parents[1]
SEARCH = ROOT / "output/hyperparameter_search"
OUTPUT = ROOT / "output/moment_check/replay"
PHYSICS_REV = "be04288:model/configs/physical.yaml"


def main():
    """search 为原搜索目录，output 为独立复现目录，不写回历史实验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", type=Path, default=SEARCH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    best = json.loads((args.search / "best_so_far.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.search / "search_manifest.json").read_text(encoding="utf-8"))
    config_file = Path(best["config_path"])
    config = load_config(config_file)
    dataset_path = Path(config["data"]["dataset_path"])

    # 用历史物理文件及数据的字节散列核实输入，而不是改动现行模型参数。
    physical = subprocess.check_output(["git", "show", PHYSICS_REV], cwd=ROOT)
    for content, key in [(physical, "physical_sha256"), (dataset_path.read_bytes(), "dataset_sha256")]:
        if hashlib.sha256(content).hexdigest() != manifest[key]:
            raise ValueError(f"历史输入不匹配：{key}")
    folder = args.output / f"trial_{best['trial']}_seed_{config['seed']}"
    folder.mkdir(parents=True, exist_ok=True)
    physical_path = folder / "physical.yaml"
    physical_path.write_bytes(physical)
    dataset = HydroDataset(dataset_path, negative_target_policy=config["data"]["negative_target_policy"],
                           physical_config=physical_path, predict_coefficient=True)
    splits = build_cross_validation_splits(split_mode="sample", n_samples=len(dataset),
        plant_counts=[len(sample["positions"]) for sample in dataset],
        n_splits=config["cross_validation"]["n_splits"], validation_fraction=config["cross_validation"]["validation_fraction"],
        seed=config["tuning"]["split_seed"])

    # 逐折核对历史测试集；仅向独立目录导出折外数据。完成标记允许断点续跑。
    for split in splits:
        name = f"fold_{split.fold}"
        dest = folder / name
        with (config_file.parent / "sample" / name / "predictions.csv").open(encoding="utf-8-sig") as stream:
            original = {row["sample_id"]: float(row["predicted_drag"]) for row in csv.DictReader(stream)}
        if set(original) != {dataset[int(index)]["sample_id"] for index in split.test_indices}:
            raise ValueError(f"{name} 原始折与重放折不同")
        if not (dest / "result.json").exists():
            evaluate_fold(config, dataset, split, "sample", dest, "test", False, folder, export_plants=True)
        # 比较每个测试样本，而不是仅比较整体指标；记录数值复现程度。
        with (dest / "predictions.csv").open(encoding="utf-8-sig") as stream:
            delta = max(abs(float(row["predicted_drag"]) - original[row["sample_id"]]) for row in csv.DictReader(stream))
        print(f"{name} 与原搜索预测最大绝对差：{delta:.9g} N", flush=True)


if __name__ == "__main__":
    main()
