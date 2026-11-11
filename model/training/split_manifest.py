"""把数据划分固定为公共清单，让 Transformer 与传统 baseline 使用相同的样本角色。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .splits import GroupSplit, build_cross_validation_splits


# 清单版本、索引字段和哈希块大小集中定义；变更版本必须显式迁移，不能静默解释。
SPLIT_MANIFEST_VERSION = 1
SPLIT_INDEX_FIELDS = ("train_indices", "validation_indices", "test_indices")
HASH_BLOCK_SIZE = 1024 * 1024


def file_sha256(path: str | Path) -> str:
    """path 是输入文件；分块返回内容摘要，用于拒绝内容已变化的同名数据集。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(HASH_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_fingerprint(payload: dict[str, Any]) -> str:
    """payload 为清单对象；返回与键顺序无关的摘要，防止分组索引被手动修改。"""

    content = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def make_split_manifest(
    dataset_path: str | Path, records: Sequence[dict[str, Any]],
    split_modes: Sequence[str], cv_config: dict[str, Any], seed: int,
) -> dict[str, Any]:
    """从 JSONL 元数据创建公共划分，不计算物理力，也不访问测量标签。

    参数：dataset_path 用于数据摘要；records 为保持原始行序的 JSON 对象；split_modes
    指要准备的分组方式；cv_config 提供折数和验证比例；seed 控制项目原有划分算法。
    返回可序列化字典，保存样本 ID、配置及每折三个集合的索引。
    """

    sample_ids = [str(record["sample_id"]) for record in records]
    if not sample_ids or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("公共划分要求非空数据集和唯一 sample_id。")
    splits_by_mode = {}
    for mode in split_modes:
        # 直接使用本项目的 sample/group 算法，不用 sklearn 另行划分。
        splits = build_cross_validation_splits(
            split_mode=mode, n_samples=len(records),
            model_ids=[int(record.get("model_id", index)) for index, record in enumerate(records)],
            plant_counts=[len(record["plants"]) for record in records],
            flow_speeds=[float(record.get("flow_speed", 0.0)) for record in records],
            n_splits=int(cv_config["n_splits"]), validation_fraction=float(cv_config["validation_fraction"]),
            seed=int(seed),
        )
        splits_by_mode[mode] = [
            {"fold": split.fold, **{field: getattr(split, field).tolist() for field in SPLIT_INDEX_FIELDS}}
            for split in splits
        ]
    return {
        "version": SPLIT_MANIFEST_VERSION, "dataset_sha256": file_sha256(dataset_path),
        "sample_ids": sample_ids, "seed": int(seed), "n_splits": int(cv_config["n_splits"]),
        "validation_fraction": float(cv_config["validation_fraction"]), "splits": splits_by_mode,
    }


def load_manifest_splits(dataset: Any, config: dict[str, Any]) -> list[GroupSplit]:
    """dataset 提供原始行序与路径，config 提供清单路径及本次划分参数；返回固定索引。

    在训练目录清理前核对数据内容、样本顺序、分组设置及索引边界。清单只支持独立
    train/validation/test 的普通交叉验证；固定流速重叠协议继续使用其原有入口。
    """

    cv_config = config["cross_validation"]
    path = Path(cv_config["split_manifest_path"])
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_digest = cv_config.get("split_manifest_fingerprint")
    if expected_digest and manifest_fingerprint(payload) != expected_digest:
        raise ValueError("公共划分清单的 fingerprint 不匹配，索引可能被修改。")
    if payload.get("version") != SPLIT_MANIFEST_VERSION:
        raise ValueError("不支持的公共划分清单版本。")
    if payload.get("dataset_sha256") != file_sha256(dataset.dataset_path):
        raise ValueError("公共划分清单的数据集内容已改变。")
    if payload.get("sample_ids") != [str(dataset[index]["sample_id"]) for index in range(len(dataset))]:
        raise ValueError("公共划分清单的 sample_id 或样本顺序不匹配。")
    for key, expected in (
        ("seed", int(config["seed"])), ("n_splits", int(cv_config["n_splits"])),
        ("validation_fraction", float(cv_config["validation_fraction"])),
    ):
        if payload.get(key) != expected:
            raise ValueError(f"公共划分清单的 {key} 与当前配置不一致。")

    mode = str(cv_config["split_mode"])
    serialized = payload.get("splits", {}).get(mode)
    if not isinstance(serialized, list) or len(serialized) != int(cv_config["n_splits"]):
        raise ValueError("公共划分清单缺少当前分组方式或折数不匹配。")
    splits = []
    all_test_indices = []
    for fold, item in enumerate(serialized):
        if item.get("fold") != fold:
            raise ValueError("公共划分的 fold 编号必须连续且从零开始。")
        arrays = {}
        for field in SPLIT_INDEX_FIELDS:
            values = item.get(field)
            if not isinstance(values, list) or not values or any(type(value) is not int for value in values):
                raise ValueError(f"公共划分的 {field} 必须是非空整数列表。")
            arrays[field] = np.asarray(values, dtype=np.int64)
        combined = np.concatenate(list(arrays.values()))
        if sorted(combined.tolist()) != list(range(len(dataset))):
            raise ValueError("公共划分的三个集合必须互不重叠，并完整覆盖数据集。")
        # 分组协议额外核对组边界，防止合法范围内的索引移动破坏按构型/株数划分的含义。
        if mode in ("model", "plant_count"):
            groups = [
                {int(dataset[int(index)]["model_id"]) if mode == "model"
                 else len(dataset[int(index)]["positions"]) for index in arrays[field]}
                for field in SPLIT_INDEX_FIELDS
            ]
            if any(groups[first] & groups[second] for first in range(len(groups)) for second in range(first)):
                raise ValueError("公共划分跨越了 model/plant_count 分组边界。")
        splits.append(GroupSplit(fold=fold, **arrays))
        all_test_indices.extend(arrays["test_indices"].tolist())
    if sorted(all_test_indices) != list(range(len(dataset))):
        raise ValueError("公共划分要求每条样本恰好进入一次外层 test。")
    return splits
