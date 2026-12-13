"""单株求解器消融运行器测试；使用临时目录、合成权重和模拟训练验证完整契约。"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

from model import run_ablation as base_runner
from model.hydro.geometry import POINT_COUNT, build_hex_coordinates
from model.tests.test_pinn_solvers import (
    TEST_STIFFNESS_MED,
    TEST_STIFFNESS_SOFT,
    _make_synthetic_latent_drag_physics_checkpoint,
    _make_synthetic_latent_physics_pinn_checkpoint,
)


TEST_SEED = 42
TEST_FOLDS = 2
TEST_MAX_EPOCHS = 1
TEST_PLANT_COUNTS = (1, 1, 2, 2, 3, 3, 4, 4)
TEST_MODEL_IDS = (1, 2, 1, 3, 2, 4, 3, 4)
TEST_FAILURE_EXIT_CODE = 7


def _create_solver_ablation_fixture(
    tmp_path: Path,
    *,
    model_overrides: dict | None = None,
    write_plots: bool = False,
) -> dict[str, Path]:
    """构建最小 schema3 数据集、基准 YAML 与两个合成 PINN 权重文件。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    coords = build_hex_coordinates()
    dataset = tmp_path / "dataset.jsonl"
    records = []
    for idx, (model_id, count) in enumerate(zip(TEST_MODEL_IDS, TEST_PLANT_COUNTS, strict=True)):
        angle = 0.0 if idx % 2 == 0 else 60.0
        speed = 0.2 + 0.1 * (idx % 3)
        grid_indices = list(range(count))
        plants = []
        for p_idx, grid_idx in enumerate(grid_indices):
            x, y = coords[grid_idx]
            plants.append(
                {
                    "plant_index": p_idx,
                    "grid_index": grid_idx,
                    "x": x,
                    "y": y,
                    "angle": angle,
                    "stiffness": TEST_STIFFNESS_SOFT if p_idx == 0 else TEST_STIFFNESS_MED,
                }
            )
        records.append(
            {
                "schema_version": 3,
                "sample_id": f"sample_{idx}",
                "model_id": model_id,
                "angle": angle,
                "flow_speed": speed,
                "vegetation_layout": "".join("1" if i in grid_indices else "0" for i in range(POINT_COUNT)),
                "plants": plants,
                "measurements": {"TX": 0.0, "TY": 0.0, "TZ": 0.0, "FX_0": 0.5 + 0.1 * idx, "FY_0": 0.0, "FZ": 0.0},
            }
        )
    dataset.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    # 基准 physical.yaml 使用极小节点数（nodes=10）加速测试里的原求解器诊断表计算。
    base_phys = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / "physical.yaml").read_text(encoding="utf-8")
    )
    base_phys["solver"]["nodes"] = 10
    base_phys["solver"]["max_iterations"] = 0
    phys_path = tmp_path / "physical_base.yaml"
    phys_path.write_text(yaml.safe_dump(base_phys, allow_unicode=True, sort_keys=False), encoding="utf-8")

    pinn_ckpt = _make_synthetic_latent_physics_pinn_checkpoint(tmp_path / "pinn_rs022.pt")
    ldp_ckpt = _make_synthetic_latent_drag_physics_checkpoint(tmp_path / "ldp_angle_frozen.pt", arm="angle_frozen")

    base_cfg: dict = {
        "data": {
            "dataset_path": str(dataset),
            "physics_config_path": str(phys_path),
        },
        "seed": TEST_SEED,
        "training": {"max_epochs": TEST_MAX_EPOCHS},
        "baselines": {"write_plots": write_plots},
        "cross_validation": {"n_splits": TEST_FOLDS},
    }
    if model_overrides is not None:
        base_cfg["model"] = model_overrides
    cfg_path = tmp_path / "base.yaml"
    cfg_path.write_text(yaml.safe_dump(base_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    return {
        "dataset": dataset,
        "config": cfg_path,
        "physical": phys_path,
        "pinn_ckpt": pinn_ckpt,
        "ldp_ckpt": ldp_ckpt,
        "output_dir": tmp_path / "solver ablation batch",
    }


def test_solver_ablation_plan_generates_six_controlled_cases_and_diagnostic_table(tmp_path: Path) -> None:
    """三求解器 × 两划分生成 6 个严格控制变量的工况及单株力对比诊断表。"""
    from model import run_single_plant_solver_ablation as runner

    fx = _create_solver_ablation_fixture(
        tmp_path,
        model_overrides={"predict_coefficient": False, "shared_coefficient": True},
    )
    argv = [
        "--config", str(fx["config"]),
        "--output-dir", str(fx["output_dir"]),
        "--pinn-checkpoint", str(fx["pinn_ckpt"]),
        "--latent-drag-checkpoint", str(fx["ldp_ckpt"]),
        "--dry-run",
    ]
    assert runner.main(argv) == 0

    root = fx["output_dir"]
    manifest = runner.read_json(root / base_runner.MANIFEST_NAME)
    assert manifest["kind"] == runner.MANIFEST_KIND
    assert len(manifest["cases"]) == 6
    assert runner.read_json(root / base_runner.SHARED_SPLITS_NAME) == manifest["shared_splits"]

    # 校验单株力诊断表覆盖数据集中全部唯一 (EI, angle, flow_speed) 且数值全部为有限正数。
    diag_path = root / runner.SINGLE_PLANT_COMPARISON_NAME
    assert diag_path.is_file()
    with diag_path.open("r", encoding="utf-8-sig", newline="") as handle:
        diag_rows = list(csv.DictReader(handle))
    assert len(diag_rows) >= 6
    for row in diag_rows:
        for col in ("seagrass_drag_n", "latent_physics_pinn_n", "latent_drag_physics_n"):
            assert float(row[col]) > 0.0

    # 去掉 physics_config_path、split_mode 和 artifact_dir 后，全部 6 份配置必须逐项一致。
    seen_backends: dict[str, str] = {}
    reference = None
    for spec in manifest["cases"]:
        cfg = yaml.safe_load((root / spec["case_id"] / base_runner.CONFIG_NAME).read_text(encoding="utf-8"))
        assert cfg["estimator"] == base_runner.TRANSFORMER_ESTIMATOR
        assert cfg["model"]["predict_coefficient"] is True
        assert cfg["model"]["shared_coefficient"] is False
        phys_file = Path(cfg["data"]["physics_config_path"])
        assert phys_file.is_file()
        phys_payload = yaml.safe_load(phys_file.read_text(encoding="utf-8"))
        seen_backends[spec["solver"]] = phys_payload["backend"]

        normalized = copy.deepcopy(cfg)
        normalized["data"].pop("physics_config_path")
        normalized["cross_validation"].pop("split_mode")
        normalized["output"].pop("artifact_dir")
        reference = normalized if reference is None else reference
        assert normalized == reference

    assert seen_backends == {
        "seagrass_drag": "seagrass_drag_v0.1.0",
        "latent_physics_pinn": "latent_physics_pinn_v1",
        "latent_drag_physics": "latent_drag_physics_v1",
    }


def test_solver_ablation_runs_resumes_handles_failure_and_plots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """完整跑通执行、跳过已完成、单工况失败继续、汇总最优标注及对比图生成。"""
    from model import run_single_plant_solver_ablation as runner

    fx = _create_solver_ablation_fixture(tmp_path, write_plots=True)
    scores = {
        ("sample", "seagrass_drag"): (9.5, 0.91),
        ("sample", "latent_physics_pinn"): (7.8, 0.95),
        ("sample", "latent_drag_physics"): (8.4, 0.93),
        ("plant_count", "seagrass_drag"): (15.0, 0.82),
        ("plant_count", "latent_physics_pinn"): (14.2, 0.85),
        ("plant_count", "latent_drag_physics"): (12.6, 0.89),
    }
    fail_once = {"sample__solver_latent_drag_physics": True}
    executed: list[str] = []

    def fake_execute(command: list[str], log_path: Path, quiet: bool) -> int:
        cfg_path = Path(command[command.index("--config") + 1])
        artifacts_dir = Path(command[command.index("--artifact-dir") + 1])
        case_id = cfg_path.parent.name
        executed.append(case_id)
        log_path.write_text(f"ran {case_id}\n", encoding="utf-8")
        if fail_once.pop(case_id, False):
            return TEST_FAILURE_EXIT_CODE
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        split_mode = cfg["cross_validation"]["split_mode"]
        solver = case_id.split("__solver_", 1)[1]
        mape, r2 = scores[(split_mode, solver)]
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        (artifacts_dir / "resolved_config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (artifacts_dir / "cv_metrics.json").write_text(
            json.dumps(
                {
                    "split_mode": split_mode,
                    "final_retraining_performed": True,
                    "folds": [{"fold": i} for i in range(TEST_FOLDS)],
                    "aggregate": {
                        "MAPE_D": mape,
                        "R2": r2,
                        "MAPE_coverage": 1.0,
                        "MAE_D": mape * 0.02,
                        "RMSE_D": mape * 0.03,
                        "sMAPE_D": mape * 0.98,
                    },
                }
            ),
            encoding="utf-8",
        )
        (artifacts_dir / "final_model.pt").write_bytes(b"fake-checkpoint")
        return 0

    monkeypatch.setattr(runner, "execute_training", fake_execute)
    argv = [
        "--config", str(fx["config"]),
        "--output-dir", str(fx["output_dir"]),
        "--pinn-checkpoint", str(fx["pinn_ckpt"]),
        "--latent-drag-checkpoint", str(fx["ldp_ckpt"]),
        "--quiet",
    ]
    # 第一次运行：1 个工况失败返回 1，其余 5 个正常完成。
    assert runner.main(argv) == 1
    assert len(executed) == 6

    # 第二次运行：自动跳过已完成的 5 个，只重跑失败的 1 个并返回 0。
    executed.clear()
    assert runner.main(argv) == 0
    assert executed == ["sample__solver_latent_drag_physics"]

    # 校验 comparison.csv 与双向对比图产物。
    with (fx["output_dir"] / "comparison.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    by_id = {row["case_id"]: row for row in rows}
    assert by_id["sample__solver_latent_physics_pinn"]["best_MAPE_D_in_split"] == "True"
    assert by_id["sample__solver_latent_physics_pinn"]["best_R2_in_split"] == "True"
    assert by_id["plant_count__solver_latent_drag_physics"]["best_MAPE_D_in_split"] == "True"
    assert by_id["plant_count__solver_latent_drag_physics"]["best_R2_in_split"] == "True"
    assert (fx["output_dir"] / "artifacts" / "comparison_MAPE_D.png").is_file()
    assert (fx["output_dir"] / "artifacts" / "comparison_R2.png").is_file()

    # --summarize-only 在不重新运行训练的前提下正常重建报表。
    executed.clear()
    assert runner.main(["--output-dir", str(fx["output_dir"]), "--summarize-only"]) == 0
    assert executed == []


def test_solver_ablation_auto_discovers_rs022_checkpoint_and_rejects_invalid_solver(tmp_path: Path) -> None:
    """自动从伪造 PINN-seagras 目录定位 rs=0.22 与 angle_frozen 权重，并拒绝非法 solver 名称。"""
    from model import run_single_plant_solver_ablation as runner

    fake_repo = tmp_path / "PINN-seagras"
    run_old = fake_repo / "myproject" / "runs" / "pinn_drag" / "20260923-200126__latent_physics"
    run_rs022 = fake_repo / "myproject" / "runs" / "pinn_drag" / "20261211-150000__latent_physics"
    run_old.mkdir(parents=True)
    run_rs022.mkdir(parents=True)
    _make_synthetic_latent_physics_pinn_checkpoint(run_old / "model.pt")
    (run_old / "run_config.json").write_text(
        json.dumps({"args": {"residual_scale": 0.10, "exclude_configs": [4, 5, 6, 7], "beam_enabled": True}})
    )
    _make_synthetic_latent_physics_pinn_checkpoint(run_rs022 / "model.pt")
    (run_rs022 / "run_config.json").write_text(
        json.dumps({"args": {"residual_scale": 0.22, "exclude_configs": None, "beam_enabled": True}})
    )

    ldp_dir = (
        fake_repo
        / "myproject"
        / "experiment_results"
        / "latent_science_20261013_followup"
        / "formal_seed7_42_123_300"
        / "seed_7"
        / "angle_frozen"
    )
    ldp_dir.mkdir(parents=True)
    _make_synthetic_latent_drag_physics_checkpoint(ldp_dir / "checkpoint.pt", arm="angle_frozen")

    assert runner.discover_latent_physics_pinn_checkpoint(fake_repo) == (run_rs022 / "model.pt").resolve()
    assert runner.discover_latent_drag_physics_checkpoint(fake_repo, arm="angle_frozen") == (ldp_dir / "checkpoint.pt").resolve()

    with pytest.raises(ValueError, match="solver"):
        runner.normalize_solvers(["seagrass_drag", "unknown_solver"])
