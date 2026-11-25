"""三种不拟合标签的刚性圆柱群体阻力模型，以及有限不规则布局的显式几何近似。"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull
from sklearn.base import BaseEstimator, RegressorMixin


# 默认物理参数集中声明。直径、密度沿用physical.yaml；浸水长度与格距由用户实测。
RIGID_BASELINE_NAMES = ("sonnenwald_2019", "etminan_2017", "liu_wang_2024")
DEFAULT_RIGID_CONFIG = {
    "diameter_m": 0.015,
    "submerged_height_m": 0.17,
    "water_density_kg_m3": 1000.0,
    "grid_spacing_m": 0.075,
    "grid_spacing_status": "measured",
    "kinematic_viscosity_m2_s": 1.0e-6,
    "viscosity_status": "assumed",
    "patch_area_m2": None,
    "liu_streamwise_spacing_m": None,
    "liu_lateral_spacing_m": None,
}
FORMULA_VERSION = "rigid-cylinder-v1"
GEOMETRY_TOLERANCE_M = 1.0e-8
FEATURES_PER_PLANT = 6
OCCUPIED_COLUMN = 0
POSITION_SLICE = slice(1, 3)
SONNENWALD_VISCOUS_DIAMETER = 6475.0  # 单位 m^-1，不能将 d 以 mm 代入。
SONNENWALD_VISCOUS_OFFSET = 32.0
SONNENWALD_INERTIAL_DIAMETER = 17.0  # 单位 m^-1。
SONNENWALD_DENSITY = 3.2
SONNENWALD_OFFSET = 0.50
SINGLE_CD_OFFSET = 1.0
SINGLE_CD_RE_FACTOR = 10.0
SINGLE_CD_RE_EXPONENT = -2.0 / 3.0
SONNENWALD_RE_RANGE = (12.0, 3838.0)
SONNENWALD_PHI_RANGE = (0.003, 0.4)
SONNENWALD_DIAMETER_RANGE_M = (0.003, 0.025)
MODEL_DOIS = {
    "sonnenwald_2019": "10.1080/00221686.2018.1494050",
    "etminan_2017": "10.1002/2016WR020090",
    "liu_wang_2024": "10.1029/2023WR036521",
}


def resolve_rigid_config(parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    """parameters 覆盖顶部默认值；返回经单位、正值和成对间距检查的独立参数字典。"""

    resolved = copy.deepcopy(DEFAULT_RIGID_CONFIG)
    resolved.update(parameters or {})
    unknown = set(resolved) - set(DEFAULT_RIGID_CONFIG)
    if unknown:
        raise ValueError(f"未知刚性圆柱参数：{sorted(unknown)}")
    for name in ("diameter_m", "submerged_height_m", "water_density_kg_m3",
                 "grid_spacing_m", "kinematic_viscosity_m2_s"):
        resolved[name] = float(resolved[name])
        if not math.isfinite(resolved[name]) or resolved[name] <= 0:
            raise ValueError(f"rigid_cylinders.{name} 必须为有限正数。")
    for name in ("patch_area_m2", "liu_streamwise_spacing_m", "liu_lateral_spacing_m"):
        if resolved[name] is not None:
            resolved[name] = float(resolved[name])
            if not math.isfinite(resolved[name]) or resolved[name] <= 0:
                raise ValueError(f"rigid_cylinders.{name} 必须为 null 或有限正数。")
    sx, sy = resolved["liu_streamwise_spacing_m"], resolved["liu_lateral_spacing_m"]
    if (sx is None) != (sy is None):
        raise ValueError("Liu–Wang 的纵横间距必须同时提供，或同时使用 null 自动近似。")
    if sx is not None and min(sx, sy) <= resolved["diameter_m"]:
        raise ValueError("Liu–Wang 的中心间距必须大于柱径。")
    for name in ("grid_spacing_status", "viscosity_status"):
        if not isinstance(resolved[name], str) or not resolved[name].strip():
            raise ValueError(f"rigid_cylinders.{name} 必须说明参数来源状态。")
    return resolved


def _patch_area(positions_m: np.ndarray, spacing_m: float) -> float:
    """positions_m 为真实柱中心坐标；spacing_m 为网格距。返回带半格距边界的面积 m²。

    将中心凸包向外扩张 spacing_m/2：面积=凸包面积+周长*r+πr²。
    单点和共线布局分别使用圆盘和胶囊面积，避免零面积；这是本项目有限斑块近似。
    """

    radius = spacing_m / 2.0
    centered = positions_m - positions_m.mean(axis=0)
    if len(positions_m) == 1:
        return math.pi * radius**2
    if np.linalg.matrix_rank(centered, tol=GEOMETRY_TOLERANCE_M) < 2:
        length = float(np.linalg.norm(positions_m[:, None] - positions_m[None, :], axis=-1).max())
        return 2.0 * radius * length + math.pi * radius**2
    hull = ConvexHull(centered)
    # scipy 的二维 volume 表示面积，area 表示周长。
    return float(hull.volume + hull.area * radius + math.pi * radius**2)


def cylinder_group_prediction(
    estimator: str, positions_grid: np.ndarray, flow_speed_m_s: float, parameters: dict[str, Any],
) -> dict[str, Any]:
    """estimator 指定论文；positions_grid 是 N×2 格距坐标；流速视作 Ub，返回力与诊断。

    parameters 为 resolve_rigid_config 的结果。忽略叶片、EI、柱顶三维绕流与自由液面，
    用配置中的实测浸水柱长计算迎流面积。结果为整组柱体阻力N，系数统一换算到Ub。
    """

    if estimator not in RIGID_BASELINE_NAMES:
        raise ValueError(f"未知刚性圆柱模型：{estimator}")
    points = np.asarray(positions_grid, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("圆柱坐标必须是非空、有限的 N×2 数组。")
    speed = float(flow_speed_m_s)
    if not math.isfinite(speed) or speed < 0:
        raise ValueError("相对流速必须为有限非负数。")
    p = parameters
    diameter, spacing, count = p["diameter_m"], p["grid_spacing_m"], len(points)
    points_m = points * spacing
    if count > 1:
        distances = np.linalg.norm(points_m[:, None] - points_m[None, :], axis=-1)
        np.fill_diagonal(distances, np.inf)
        if distances.min() <= diameter + GEOMETRY_TOLERANCE_M:
            raise ValueError("真实中心距必须大于柱径；请检查 grid_spacing_m 或重复坐标。")
    area = p["patch_area_m2"] or _patch_area(points_m, spacing)
    occupied_area = count * math.pi * diameter**2 / 4.0
    if occupied_area >= area:
        raise ValueError("斑块面积必须大于所有圆柱的平面实体面积。")
    # 单株没有邻株作用，取稀疏极限；避免人为边界面积制造单株群体修正。
    fraction = occupied_area / area if count > 1 else 0.0
    velocity_factor = 1.0
    sx = sy = None
    if estimator == "sonnenwald_2019":
        velocity_factor = 1.0 / (1.0 - fraction)  # Up=Ub/(1-phi)，均匀冠层近似。
    elif estimator == "etminan_2017":
        velocity_factor = 1.0 / (1.0 - math.sqrt(2.0 * fraction / math.pi))
    elif count > 1:
        sx, sy = p["liu_streamwise_spacing_m"], p["liu_lateral_spacing_m"]
        if sx is None:
            # 用带一格距边界的沿流包围盒估计等效行列；完整方格阵列可恢复其格距。
            # 不把任意投影坐标都当作独立一行，以免斜向旋转产生非物理的极小间距。
            extent_x, extent_y = np.ptp(points_m, axis=0) + spacing
            columns = min(count, max(1, int(np.rint(math.sqrt(count * extent_x / extent_y)))))
            rows = count / columns
            sx, sy = float(extent_x / columns), float(extent_y / rows)
        if min(sx, sy) <= diameter:
            raise ValueError("等效纵横间距小于柱径；请显式提供有效 liu_*_spacing_m。")
        blockage = 1.0 / (1.0 - math.pi * diameter / (4.0 * sy))
        sheltering = math.sqrt(1.0 - math.sqrt(diameter / sx))
        velocity_factor = blockage * sheltering
        area = count * sx * sy  # Liu等效阵列面积与其密度保持一致。
        fraction = math.pi * diameter**2 / (4.0 * sx * sy)

    reference_speed = speed * velocity_factor
    reynolds = reference_speed * diameter / p["kinematic_viscosity_m2_s"]
    frontal_area = count * diameter * p["submerged_height_m"]
    # 静水力严格为0。Re=0时Cd发散，诊断输出null，避免0*inf生成NaN。
    coefficient = bulk_coefficient = None
    force = 0.0
    if speed > 0:
        if estimator == "sonnenwald_2019":
            coefficient = 2.0 * ((SONNENWALD_VISCOUS_DIAMETER * diameter + SONNENWALD_VISCOUS_OFFSET) / reynolds
                                 + SONNENWALD_INERTIAL_DIAMETER * diameter
                                 + SONNENWALD_DENSITY * fraction + SONNENWALD_OFFSET)
        else:
            coefficient = SINGLE_CD_OFFSET + SINGLE_CD_RE_FACTOR * reynolds**SINGLE_CD_RE_EXPONENT
        bulk_coefficient = coefficient * velocity_factor**2
        force = 0.5 * p["water_density_kg_m3"] * frontal_area * bulk_coefficient * speed**2
    applicability = "finite_patch_and_submerged_cylinder_approximation"
    if estimator == "sonnenwald_2019" and not (
        SONNENWALD_RE_RANGE[0] <= reynolds <= SONNENWALD_RE_RANGE[1]
        and SONNENWALD_PHI_RANGE[0] <= fraction <= SONNENWALD_PHI_RANGE[1]
        and SONNENWALD_DIAMETER_RANGE_M[0] <= diameter <= SONNENWALD_DIAMETER_RANGE_M[1]
    ):
        applicability += ";outside_reported_validation_range"
    return {
        "predicted_drag": float(force), "rigid_cd_bulk": bulk_coefficient,
        "rigid_cd_reference": coefficient, "rigid_reference_speed_m_s": reference_speed,
        "rigid_reynolds": reynolds, "rigid_solid_fraction": fraction,
        "rigid_patch_area_m2": area, "rigid_frontal_area_m2": frontal_area,
        "rigid_streamwise_spacing_m": sx, "rigid_lateral_spacing_m": sy,
        "rigid_grid_spacing_status": p["grid_spacing_status"],
        "rigid_viscosity_status": p["viscosity_status"], "rigid_cylinder_only": True,
        "rigid_applicability": applicability,
    }


class RigidCylinderRegressor(RegressorMixin, BaseEstimator):
    """兼容现有joblib接口的固定公式预测器；fit只校验参数，不根据y学习任何系数。"""

    def __init__(self, estimator: str, parameters: dict[str, Any] | None = None):
        """estimator 为三篇论文标识；parameters 为有单位的刚性参数，不包含训练超参数。"""
        self.estimator = estimator
        self.parameters = parameters

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> RigidCylinderRegressor:
        """X 为项目固定槽位特征，y仅为兼容接口接收且完全不读取；返回本预测器。"""
        self.parameters_ = resolve_rigid_config(self.parameters)
        self.n_features_in_ = np.asarray(X).shape[1]
        self.predict_details(X)  # 在保存产物之前检查真实几何和公式定义域。
        return self

    def predict_details(self, X: np.ndarray) -> list[dict[str, Any]]:
        """X 为样本×特征矩阵；只解码占用、x/y和流速，返回每样本力及物理诊断。"""
        features = np.asarray(X, dtype=np.float64)
        if features.ndim != 2 or (features.shape[1] - 1) % FEATURES_PER_PLANT:
            raise ValueError("刚性baseline需要固定槽位特征和末列流速。")
        parameters = getattr(self, "parameters_", None) or resolve_rigid_config(self.parameters)
        details = []
        for row in features:
            plants = row[:-1].reshape(-1, FEATURES_PER_PLANT)
            positions = plants[plants[:, OCCUPIED_COLUMN] > 0, POSITION_SLICE]
            details.append(cylinder_group_prediction(self.estimator, positions, row[-1], parameters))
        return details

    def predict(self, X: np.ndarray) -> np.ndarray:
        """X 为相同特征矩阵；返回一维群体总阻力数组，单位N。"""
        return np.asarray([row["predicted_drag"] for row in self.predict_details(X)])
