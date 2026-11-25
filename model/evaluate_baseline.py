"""恢复 .joblib baseline 模型，沿用训练特征、标签策略和留出测试范围进行评估。"""

from __future__ import annotations

import argparse
from pathlib import Path

from model.baselines import encode_dataset, load_bundle, predict_rows, write_json, write_prediction_artifacts
from model.evaluate import _select_evaluation_indices
from model.hydro.data import HydroDataset
from model.training.split_manifest import file_sha256


# CLI 默认值集中定义；checkpoint 必须显式提供，省略数据时恢复模型中的原始 JSONL。
DEFAULT_DATA_PATH = None
DEFAULT_OUTPUT_DIR = None
DEFAULT_EXTERNAL_DATA = False
DEFAULT_EVALUATION_PREFIX = "evaluation"


def main(argv: list[str] | None = None) -> int:
    """argv 为 CLI 列表；恢复模型及缩放器，输出总力预测、指标和明确的评估范围。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="fold 模型或 final_model.joblib")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="额外数据需要同时声明 --external-data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="默认写入模型旁的 evaluation 目录")
    parser.add_argument("--external-data", action="store_true", default=DEFAULT_EXTERNAL_DATA, help="对外部数据全部样本评估")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.checkpoint)
    metadata = bundle["checkpoint_metadata"]
    original_path = Path(metadata["dataset_path"]).resolve()
    dataset_path = args.data.expanduser().resolve() if args.data else original_path
    if not args.external_data and dataset_path != original_path:
        raise ValueError("替换 baseline 原数据时必须声明 --external-data。")
    digest = file_sha256(dataset_path)
    if not args.external_data and digest != metadata["dataset_sha256"]:
        raise ValueError("baseline 原数据内容已改变；外部评估需声明 --external-data。")
    dataset = HydroDataset(dataset_path, negative_target_policy=metadata["negative_target_policy"], predict_coefficient=False)
    features, _ = encode_dataset(dataset, bundle["feature_schema"])
    indices, scope = _select_evaluation_indices(dataset, metadata, args.external_data)
    rows = predict_rows(bundle, dataset, features, indices)
    for row in rows:
        row["evaluation_scope"] = scope
    output_dir = args.output_dir.expanduser().resolve() if args.output_dir else args.checkpoint.resolve().parent / DEFAULT_EVALUATION_PREFIX
    metrics = write_prediction_artifacts(output_dir, DEFAULT_EVALUATION_PREFIX, rows, bundle["config"])
    write_json(output_dir / "evaluation_context.json", {
        "estimator": bundle["estimator"], "evaluation_scope": scope, "sample_count": len(rows),
        "checkpoint_path": str(args.checkpoint.resolve()), "dataset_path": str(dataset_path),
        "dataset_sha256": digest, "predict_coefficient": False,
        "physical_config": metadata.get("physical_config"),
    })
    print(f"{bundle['estimator']} 评估完成：scope={scope}，样本={len(rows)}，RMSE_D={metrics['RMSE_D']:.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
