"""PINN 单株求解器后端（LatentPhysicsPINN / LatentDragPhysics）与 PhysicalConfig 集成测试。"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from model.hydro.calculated_force import _cached_single_drag
from model.hydro.data import HydroDataset, MirrorTrainingDataset, collate_hydro_samples
from model.hydro.geometry import POINT_COUNT, build_hex_coordinates
from model.hydro.physics import load_physical_config
from model.models import HydroTransformer


REPO_ROOT = Path(__file__).resolve().parents[2]
PINN_REPO = REPO_ROOT.parent / "PINN-seagras"
TEST_FLOW_SPEED = 0.3
TEST_STIFFNESS_SOFT = 8.0e-7
TEST_STIFFNESS_MED = 5.907e-6
TEST_STIFFNESS_STIFF = 2.08e-5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _base_geometry_blocks() -> dict:
    """复用项目物理配置中的几何、材料、流体与阻力系数区块。"""
    payload = load_physical_config().to_dict()
    return {
        "version": 3,
        "drag_unit": "N",
        "geometry": deepcopy(payload["geometry"]),
        "material": deepcopy(payload["material"]),
        "fluid": deepcopy(payload["fluid"]),
        "drag": deepcopy(payload["drag"]),
    }


def _make_synthetic_latent_physics_pinn_checkpoint(path: Path) -> Path:
    """在临时目录生成一个结构完整、无需外部依赖的 LatentPhysicsPINN checkpoint。"""
    from model.hydro.pinn_solvers import LatentPhysicsPINN

    torch.manual_seed(7)
    args = {
        "hidden": 32,
        "depth": 2,
        "residual_scale": 0.22,
        "cd_log_range": 1.0,
        "shielding_min": 0.25,
        "shielding_max": 1.10,
        "reconfiguration_min": 0.02,
        "reconfiguration_max": 1.80,
        "column_log_range": 0.05,
        "beam_enabled": True,
        "beam_n_quad": 16,
        "beam_n_fsi": 6,
        "beam_n_modes": 5,
        "e_param_embed": 16,
        "latent_dim": 10,
        "param_net_depth": 1,
        "residual_mlp": 0,
        "e_shrink": 0.0,
    }
    model = LatentPhysicsPINN(input_dim=23, **args)
    meta = {
        "args": args,
        "normalization": {
            "feature_mean": [0.0] * 23,
            "feature_std": [1.0] * 23,
        },
    }
    torch.save({"model_state": model.state_dict(), "meta": meta}, path)
    return path


def _make_synthetic_latent_drag_physics_checkpoint(path: Path, arm: str = "angle_frozen") -> Path:
    """在临时目录生成一个结构完整、无需外部依赖的 LatentDragPhysics ClosureModel checkpoint。"""
    from dataclasses import asdict

    from model.hydro.pinn_solvers import (
        LATENT_DRAG_FEATURE_SCHEMA_VERSION,
        LATENT_DRAG_FORMAT_VERSION,
        LATENT_DRAG_MODEL_SPEC,
        LATENT_DRAG_PHYSICS_VERSION,
        BeamConfig,
        ClosureModel,
    )

    torch.manual_seed(7)
    physics_config = asdict(BeamConfig(n_modes=5, n_quad=16))
    norm = {
        "force_scale": 0.5,
        "feature_schema_version": LATENT_DRAG_FEATURE_SCHEMA_VERSION,
        "closure": {"mean": [0.0] * 5, "std": [1.0] * 5},
        "ann": {"mean": [0.0] * 11, "std": [1.0] * 11},
        "angle": {"mean": [0.0] * 8, "std": [1.0] * 8},
    }
    model = ClosureModel(arm=arm, norm=norm, config=physics_config, seed=7).double()
    ckpt = {
        "format_version": LATENT_DRAG_FORMAT_VERSION,
        "physics_version": LATENT_DRAG_PHYSICS_VERSION,
        "feature_schema_version": LATENT_DRAG_FEATURE_SCHEMA_VERSION,
        "architecture": deepcopy(LATENT_DRAG_MODEL_SPEC),
        "arm": arm,
        "seed": 7,
        "physics_config": physics_config,
        "normalization": norm,
        "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "state_dict": model.state_dict(),
    }
    torch.save(ckpt, path)
    return path


def _pinn_payload(backend: str, checkpoint_path: Path, *, include_sha256: bool = False) -> dict:
    payload = _base_geometry_blocks()
    payload["backend"] = backend
    solver: dict[str, object] = {
        "checkpoint_path": str(checkpoint_path),
        "blade_covered_height_m": 0.17,
        "blade_spacing_m": 0.0275,
        "dynamic_viscosity_pa_s": 0.001,
    }
    if include_sha256:
        solver["checkpoint_sha256"] = _sha256(checkpoint_path)
    payload["solver"] = solver
    return payload


def _write_schema3_dataset(path: Path) -> Path:
    coords = build_hex_coordinates()
    indices = (0, 3, 18)
    records = []
    for sample_idx, (angle, speed) in enumerate(((0.0, 0.2), (60.0, 0.3), (120.0, 0.4))):
        plants = []
        for p_idx, grid_idx in enumerate(indices):
            x, y = coords[grid_idx]
            plants.append(
                {
                    "plant_index": p_idx,
                    "grid_index": grid_idx,
                    "x": x,
                    "y": y,
                    "angle": angle,
                    "stiffness": (TEST_STIFFNESS_SOFT, TEST_STIFFNESS_MED, TEST_STIFFNESS_STIFF)[p_idx],
                }
            )
        records.append(
            {
                "schema_version": 3,
                "sample_id": f"s_{sample_idx}",
                "model_id": sample_idx + 1,
                "angle": angle,
                "flow_speed": speed,
                "vegetation_layout": "".join("1" if i in indices else "0" for i in range(POINT_COUNT)),
                "plants": plants,
                "measurements": {"TX": 0, "TY": 0, "TZ": 0, "FX_0": 0.8 + 0.2 * sample_idx, "FY_0": 0, "FZ": 0},
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_latent_physics_pinn_backend_computes_positive_cached_force(tmp_path: Path) -> None:
    """LatentPhysicsPINN 后端计算有限正力、零速归零、区分刚度/流速并命中缓存。"""
    _cached_single_drag.cache_clear()
    ckpt = _make_synthetic_latent_physics_pinn_checkpoint(tmp_path / "pinn_model.pt")
    physical = load_physical_config(_pinn_payload("latent_physics_pinn_v1", ckpt))

    f0 = physical.single_drag_for_angle(0.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_MED)
    assert math.isfinite(f0) and f0 > 0.0
    assert physical.single_drag_for_angle(360.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_MED) == f0
    assert _cached_single_drag.cache_info().hits == 1

    assert physical.single_drag_for_angle(0.0, 0.0, stiffness=TEST_STIFFNESS_MED) == 0.0
    f_fast = physical.single_drag_for_angle(0.0, 0.4, stiffness=TEST_STIFFNESS_MED)
    f_stiff = physical.single_drag_for_angle(0.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_STIFF)
    assert f_fast > f0
    assert f_stiff != pytest.approx(f0)


def test_latent_drag_physics_backend_computes_positive_cached_force(tmp_path: Path) -> None:
    """LatentDragPhysics 后端计算有限正力、零速归零并区分角度与刚度。"""
    _cached_single_drag.cache_clear()
    ckpt = _make_synthetic_latent_drag_physics_checkpoint(tmp_path / "ldp_ckpt.pt", arm="angle_frozen")
    physical = load_physical_config(_pinn_payload("latent_drag_physics_v1", ckpt))

    f0 = physical.single_drag_for_angle(0.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_MED)
    f60 = physical.single_drag_for_angle(60.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_MED)
    assert math.isfinite(f0) and f0 > 0.0
    assert math.isfinite(f60) and f60 > 0.0
    assert f0 != pytest.approx(f60)
    assert physical.single_drag_for_angle(360.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_MED) == f0
    assert physical.single_drag_for_angle(0.0, 0.0, stiffness=TEST_STIFFNESS_MED) == 0.0


@pytest.mark.parametrize("backend", ("latent_physics_pinn_v1", "latent_drag_physics_v1"))
def test_pinn_backends_roundtrip_and_validate_checkpoint_sha256(tmp_path: Path, backend: str) -> None:
    """to_dict 自动写入 checkpoint_sha256，往返一致；权重被篡改或缺失时立即报错。"""
    ckpt = (
        _make_synthetic_latent_physics_pinn_checkpoint(tmp_path / "model.pt")
        if backend == "latent_physics_pinn_v1"
        else _make_synthetic_latent_drag_physics_checkpoint(tmp_path / "model.pt")
    )
    physical = load_physical_config(_pinn_payload(backend, ckpt, include_sha256=False))
    exported = physical.to_dict()
    assert exported["backend"] == backend
    assert exported["solver"]["checkpoint_sha256"] == _sha256(ckpt)

    restored = load_physical_config(exported)
    assert restored.to_dict() == exported
    assert restored.single_drag_for_angle(60.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_MED) == (
        physical.single_drag_for_angle(60.0, TEST_FLOW_SPEED, stiffness=TEST_STIFFNESS_MED)
    )

    # 篡改权重文件后，携带旧 sha256 的配置必须拒绝加载。
    ckpt.write_bytes(ckpt.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="sha256"):
        load_physical_config(exported)


@pytest.mark.parametrize("backend", ("latent_physics_pinn_v1", "latent_drag_physics_v1"))
def test_pinn_backends_reject_invalid_solver_config_and_missing_stiffness(tmp_path: Path, backend: str) -> None:
    """非法权重路径、负黏度/间距或 v3 缺省 stiffness 必须提前报错。"""
    missing_payload = _pinn_payload(backend, tmp_path / "does_not_exist.pt")
    with pytest.raises((FileNotFoundError, ValueError)):
        load_physical_config(missing_payload)

    ckpt = (
        _make_synthetic_latent_physics_pinn_checkpoint(tmp_path / "ok.pt")
        if backend == "latent_physics_pinn_v1"
        else _make_synthetic_latent_drag_physics_checkpoint(tmp_path / "ok.pt")
    )
    bad_visc = _pinn_payload(backend, ckpt)
    bad_visc["solver"]["dynamic_viscosity_pa_s"] = 0.0
    with pytest.raises(ValueError, match="dynamic_viscosity_pa_s"):
        load_physical_config(bad_visc)

    physical = load_physical_config(_pinn_payload(backend, ckpt))
    with pytest.raises(ValueError, match="stiffness"):
        physical.single_drag_for_angle(0.0, TEST_FLOW_SPEED, None)


@pytest.mark.parametrize("backend", ("latent_physics_pinn_v1", "latent_drag_physics_v1"))
def test_pinn_backends_integrate_with_hydro_dataset_mirror_and_transformer(tmp_path: Path, backend: str) -> None:
    """新后端无缝驱动 HydroDataset、MirrorTrainingDataset 与 HydroTransformer 前向计算。"""
    ckpt = (
        _make_synthetic_latent_physics_pinn_checkpoint(tmp_path / "model.pt")
        if backend == "latent_physics_pinn_v1"
        else _make_synthetic_latent_drag_physics_checkpoint(tmp_path / "model.pt")
    )
    dataset_path = _write_schema3_dataset(tmp_path / "dataset.jsonl")
    physical = load_physical_config(_pinn_payload(backend, ckpt))

    dataset = HydroDataset(dataset_path, physical_config=physical, predict_coefficient=True)
    mirrored = MirrorTrainingDataset(dataset)
    batch = collate_hydro_samples([mirrored[0], mirrored[len(dataset)]])
    assert torch.all(batch["single_drag"][batch["plant_mask"]] > 0.0)
    assert torch.all(torch.isfinite(batch["single_drag"]))

    model = HydroTransformer(d_model=32, n_heads=2, n_layers=1, ffn_dim=64, predict_coefficient=True)
    output = model(
        batch["positions"],
        batch["single_drag"],
        batch["global_features"],
        batch["plant_mask"],
        plant_angles=batch["plant_angles"],
        plant_stiffness=batch["plant_stiffness"],
    )
    assert torch.all(torch.isfinite(output["total_drag"]))
    assert torch.all(output["total_drag"] > 0.0)


def test_real_upstream_pinn_checkpoints_match_reference_parity() -> None:
    """若同级 PINN-seagras 仓库存在，核验本推理实现与上游参考权重输出逐值一致。"""
    archive_ckpt = PINN_REPO / "myproject" / "runs" / "pinn_drag" / "ARCHIVE_latent_physics_BEST" / "model.pt"
    ldp_ckpt = (
        PINN_REPO
        / "myproject"
        / "experiment_results"
        / "latent_science_20261013_followup"
        / "formal_seed7_42_123_300"
        / "seed_7"
        / "angle_frozen"
        / "checkpoint.pt"
    )
    if not archive_ckpt.is_file() or not ldp_ckpt.is_file():
        pytest.skip("Sibling PINN-seagras repository checkpoints not found.")

    pinn_phys = load_physical_config(_pinn_payload("latent_physics_pinn_v1", archive_ckpt))
    ldp_phys = load_physical_config(_pinn_payload("latent_drag_physics_v1", ldp_ckpt))

    # 与上游 train_latent_physics_pinn.py（ARCHIVE_latent_physics_BEST）逐值对齐。
    f_pinn_0 = pinn_phys.single_drag_for_angle(0.0, 0.4, stiffness=TEST_STIFFNESS_MED)
    f_pinn_60 = pinn_phys.single_drag_for_angle(60.0, 0.4, stiffness=TEST_STIFFNESS_MED)
    assert f_pinn_0 == pytest.approx(0.628473281860, rel=1e-6, abs=1e-7)
    assert f_pinn_60 == pytest.approx(0.710270404816, rel=1e-6, abs=1e-7)

    # 与上游 latent_closure.LatentDragPhysics + ClosureModel（seed_7/angle_frozen）精确对齐。
    f_ldp_0 = ldp_phys.single_drag_for_angle(0.0, 0.4, stiffness=TEST_STIFFNESS_MED)
    f_ldp_60 = ldp_phys.single_drag_for_angle(60.0, 0.4, stiffness=TEST_STIFFNESS_MED)
    assert f_ldp_0 == pytest.approx(0.472902809921, rel=1e-10, abs=1e-11)
    assert f_ldp_60 == pytest.approx(0.908238451876, rel=1e-10, abs=1e-11)
