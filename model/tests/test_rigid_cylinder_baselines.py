"""用独立数值、物理极限和输入不变性检查三篇圆柱公式，防止参考速度混用。"""

from __future__ import annotations

import math

import joblib
import numpy as np
import pytest

from model.training.config import load_config

from model.hydro.rigid_cylinder_baselines import (
    RIGID_BASELINE_NAMES, RigidCylinderRegressor, cylinder_group_prediction, resolve_rigid_config,
)


# 手算工况：四柱，直径1cm、浸水20cm、断面平均速度0.1m/s。
TEST_POINTS = np.asarray([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
TEST_SPEED = 0.1
TEST_PARAMETERS = {"diameter_m": 0.01, "submerged_height_m": 0.2, "grid_spacing_m": 0.05}
TEST_TRANSLATION = np.asarray([12., -7.])
TEST_FRACTION_SONNENWALD = 0.2
TEST_FRACTION_ETMINAN = math.pi / 8.0
TEST_CD_SONNENWALD = 2.7748
TEST_FORCE_SONNENWALD = 0.173425
TEST_FORCE_ETMINAN = 0.170079368399159
TEST_FORCE_LIU = 0.0863496042078728
TEST_LIU_SX = 0.04
TEST_LIU_SY = math.pi * 0.01 / 2.0
TEST_FEATURE_WIDTH = 223
TEST_PLANT_WIDTH = 6
TEST_ALTERED_IGNORED_FEATURES = 123.0
TEST_LABEL = 999999.0
TEST_RELATIVE_TOLERANCE = 1.0e-12
MEASURED_GRID_SPACING_M = 0.075  # 用户提供的实际网格中心距。
MEASURED_IMMERSED_LENGTH_M = 0.17  # 用户提供的实际浸水长度。


def _parameters(fraction=None, **overrides):
    """fraction 指定独立手算密度；overrides 覆盖参数，返回已校验的完整配置。"""
    values = {**TEST_PARAMETERS, **overrides}
    if fraction is not None:
        values["patch_area_m2"] = len(TEST_POINTS) * math.pi * values["diameter_m"]**2 / (4 * fraction)
    return resolve_rigid_config(values)


def test_reference_velocities_and_independent_force_values():
    """分别核对三篇手算数值；若错误地统一乘Ub²，三个受力断言都会失败。"""
    sonnenwald = cylinder_group_prediction("sonnenwald_2019", TEST_POINTS, TEST_SPEED,
                                           _parameters(TEST_FRACTION_SONNENWALD))
    assert sonnenwald["rigid_reference_speed_m_s"] == pytest.approx(0.125)
    assert sonnenwald["rigid_cd_reference"] == pytest.approx(TEST_CD_SONNENWALD)
    assert sonnenwald["predicted_drag"] == pytest.approx(TEST_FORCE_SONNENWALD, rel=TEST_RELATIVE_TOLERANCE)
    etminan = cylinder_group_prediction("etminan_2017", TEST_POINTS, TEST_SPEED,
                                        _parameters(TEST_FRACTION_ETMINAN))
    assert etminan["rigid_reference_speed_m_s"] == pytest.approx(2 * TEST_SPEED)
    assert etminan["predicted_drag"] == pytest.approx(TEST_FORCE_ETMINAN, rel=TEST_RELATIVE_TOLERANCE)
    liu = cylinder_group_prediction("liu_wang_2024", TEST_POINTS, TEST_SPEED,
                                    _parameters(liu_streamwise_spacing_m=TEST_LIU_SX,
                                                liu_lateral_spacing_m=TEST_LIU_SY))
    assert liu["rigid_reference_speed_m_s"] == pytest.approx(math.sqrt(2) * TEST_SPEED)
    assert liu["predicted_drag"] == pytest.approx(TEST_FORCE_LIU, rel=TEST_RELATIVE_TOLERANCE)


@pytest.mark.parametrize("estimator", RIGID_BASELINE_NAMES)
def test_zero_speed_geometry_symmetry_and_single_cylinder(estimator):
    """estimator 覆盖三篇：静水、平移、横流镜像、单株与共线布局均有明确行为。"""
    p = _parameters()
    reference = cylinder_group_prediction(estimator, TEST_POINTS, TEST_SPEED, p)
    for points in (TEST_POINTS + TEST_TRANSLATION, TEST_POINTS * [1, -1], TEST_POINTS[::-1]):
        moved = cylinder_group_prediction(estimator, points, TEST_SPEED, p)
        assert moved["predicted_drag"] == pytest.approx(reference["predicted_drag"])
    still = cylinder_group_prediction(estimator, TEST_POINTS, 0.0, p)
    assert still["predicted_drag"] == 0 and still["rigid_cd_bulk"] is None
    single = cylinder_group_prediction(estimator, TEST_POINTS[:1], TEST_SPEED, p)
    assert single["rigid_solid_fraction"] == 0
    assert single["rigid_reference_speed_m_s"] == TEST_SPEED
    line = cylinder_group_prediction(estimator, TEST_POINTS[:2], TEST_SPEED, p)
    assert line["rigid_patch_area_m2"] > 0 and line["predicted_drag"] > 0
    with pytest.raises(ValueError, match="中心距"):
        cylinder_group_prediction(estimator, np.zeros_like(TEST_POINTS), TEST_SPEED, p)


@pytest.mark.parametrize("estimator", RIGID_BASELINE_NAMES)
def test_no_label_fit_ignored_blades_and_joblib_restore(tmp_path, estimator):
    """tmp_path 存临时模型；改变标签、叶片朝向和EI特征不得改变刚性预测。"""
    features = np.zeros((1, TEST_FEATURE_WIDTH))
    for index, point in enumerate(TEST_POINTS):
        offset = index * TEST_PLANT_WIDTH
        features[0, offset:offset + 3] = [1, *point]
    features[0, -1] = TEST_SPEED
    model = RigidCylinderRegressor(estimator, _parameters()).fit(features, [TEST_LABEL])
    expected = model.predict(features)
    changed = features.copy()
    changed[0, :-1].reshape(-1, TEST_PLANT_WIDTH)[:, 3:] = TEST_ALTERED_IGNORED_FEATURES
    model.fit(changed, [-TEST_LABEL])
    np.testing.assert_array_equal(model.predict(changed), expected)
    path = tmp_path / "rigid.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(features), expected)


def test_regular_grid_spacing_and_invalid_physical_parameters():
    """规则2×2阵列恢复格距；拒绝负黏度、半套间距和非法密度。"""
    result = cylinder_group_prediction("liu_wang_2024", TEST_POINTS, TEST_SPEED, _parameters())
    assert result["rigid_streamwise_spacing_m"] == pytest.approx(TEST_PARAMETERS["grid_spacing_m"])
    assert result["rigid_lateral_spacing_m"] == pytest.approx(TEST_PARAMETERS["grid_spacing_m"])
    assert result["rigid_grid_spacing_status"] == "measured"
    with pytest.raises(ValueError, match="有限正数"):
        resolve_rigid_config({"kinematic_viscosity_m2_s": -1})
    with pytest.raises(ValueError, match="同时"):
        resolve_rigid_config({"liu_streamwise_spacing_m": TEST_LIU_SX})
    with pytest.raises(ValueError, match="斑块面积"):
        cylinder_group_prediction("etminan_2017", TEST_POINTS, TEST_SPEED, _parameters(patch_area_m2=1e-8))


def test_measured_geometry_defaults_match_active_yaml():
    """同时核对代码缺省值与活动YAML，防止独立入口和消融入口使用不同测量参数。"""
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
    defaults = resolve_rigid_config()
    active = resolve_rigid_config(load_config(config_path)["baselines"]["rigid_cylinders"])
    for parameters in (defaults, active):
        assert parameters["grid_spacing_m"] == MEASURED_GRID_SPACING_M
        assert parameters["submerged_height_m"] == MEASURED_IMMERSED_LENGTH_M
        assert parameters["grid_spacing_status"] == "measured"
