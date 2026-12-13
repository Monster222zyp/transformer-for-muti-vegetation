"""PINN 单株水草阻力推理适配层（零 h5py/matplotlib 依赖）。

本模块忠实复现上游 ``PINN-seagras``（``dual-protocol-rs022`` 分支）的两套可泛化
几何参数的单株物理神经求解器的纯推理前向传播，供 ``PhysicalConfig`` 按需调用：

1. ``LatentPhysicsPINN``（``latent_physics_pinn_v1``）：
   对应 ``myproject/train_latent_physics_pinn.py`` 的潜物理 PINN（编码器 +
   E 参数网络 + 模态欧拉-伯努利梁 ``BeamPhysics`` + 限幅残差）。
2. ``LatentDragPhysics + ClosureModel``（``latent_drag_physics_v1``）：
   对应 ``myproject/experiment_results/latent_science_20261013_followup/``
   的有限转角不可伸长悬臂梁求解器 + 无量纲角度不变量闭合网络。

推理仅依赖 ``numpy``、``scipy`` 与 ``torch``，不导入 ``h5py`` 或 ``deepxde``，
可在项目默认 ``Transformer`` 环境中直接运行；权重按 ``(路径, sha256)`` 缓存，
单株工况阻力则由上层 ``calculated_force._cached_single_drag`` 缓存。
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.polynomial.legendre import legder, legfit, leggauss, legint, legval, legvander
from scipy.special import eval_jacobi
from torch import nn


RHO_DEFAULT = 1000.0
CA_MEDIAN = 13.9
CA_PRIOR_WIDTH = 2.0
E_SHRINK_CENTRE = 6.28
MAX_BEAM_MODES = 20
MODEL_CACHE_SIZE = 16

LATENT_DRAG_FORMAT_VERSION = 2
LATENT_DRAG_PHYSICS_VERSION = "geometrically_exact_normal_drag_jacobi_v1"
LATENT_DRAG_FEATURE_SCHEMA_VERSION = "state5_plus_angle_invariants_v1"
LATENT_DRAG_ARMS = (
    "fixed_physics",
    "output_gain",
    "scalar_load",
    "neural_frozen",
    "neural_coupled",
    "plain_ann",
    "angle_frozen",
    "angle_coupled",
)
LATENT_DRAG_TRAINABLE_ARMS = tuple(a for a in LATENT_DRAG_ARMS if a != "fixed_physics")
LATENT_DRAG_ANGLE_NAMES = ["mean_sin2_theta", "std_sin2_theta", "mean_pair_sin2_delta"]
LATENT_DRAG_MODEL_SPEC = {
    "activation": "SiLU",
    "hidden": [16, 16],
    "closure_inputs": 5,
    "angle_closure_inputs": 8,
    "ann_inputs": 11,
    "multiplier": "exp(log(2)*tanh(g))",
    "stem_cd": 1.2,
    "leaf_cd_prior": 2.0,
    "shielding": 1.0,
    "angles": "raw angles unchanged",
    "angle_features": LATENT_DRAG_ANGLE_NAMES,
}


def file_sha256(path: Path) -> str:
    """流式计算权重文件 SHA-256 十六进制摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_raw_input_17(
    *,
    flow_velocity_m_s: float,
    young_modulus_pa: float,
    cylinder_diameter_m: float,
    cylinder_height_m: float,
    blade_length_m: float,
    blade_thickness_m: float,
    blade_height_m: float,
    blades_per_column: int,
    initial_angles_deg: tuple[float, float, float],
    water_density_kg_m3: float,
    blade_drag_coefficient: float,
    cylinder_drag_coefficient: float,
    blade_covered_height_m: float,
    blade_spacing_m: float,
    dynamic_viscosity_pa_s: float,
    dtype: Any = np.float32,
) -> np.ndarray:
    """按上游 17 维物理特征顺序构造形状 ``(1, 17)`` 的输入矩阵。

    顺序：``[U, Re, Ca, E, h, t, theta1, theta2, theta3, D, H, L, H_soft, b,
    N_per_column, Cd_soft, Cd_cyl]``。
    """
    if len(initial_angles_deg) != 3:
        raise ValueError(f"PINN 单株求解器要求 3 列初始迎流角，当前收到 {len(initial_angles_deg)} 列。")
    re = water_density_kg_m3 * flow_velocity_m_s * cylinder_diameter_m / dynamic_viscosity_pa_s
    ca = (
        6.0
        * water_density_kg_m3
        * blade_drag_coefficient
        * (flow_velocity_m_s ** 2)
        * (blade_length_m ** 3)
        / max(young_modulus_pa * (blade_thickness_m ** 3), 1e-12)
    )
    row = [
        flow_velocity_m_s,
        re,
        ca,
        young_modulus_pa,
        blade_height_m,
        blade_thickness_m,
        initial_angles_deg[0],
        initial_angles_deg[1],
        initial_angles_deg[2],
        cylinder_diameter_m,
        cylinder_height_m,
        blade_length_m,
        blade_covered_height_m,
        blade_spacing_m,
        float(blades_per_column),
        blade_drag_coefficient,
        cylinder_drag_coefficient,
    ]
    return np.asarray([row], dtype=dtype)


# ---------------------------------------------------------------------------
# 1. LatentPhysicsPINN (dual-protocol-rs022)
# ---------------------------------------------------------------------------


def build_latent_physics_features(raw_x: np.ndarray) -> np.ndarray:
    """将 ``(N, 17)`` 原始物理量变换为 ``LatentPhysicsPINN`` 所需的 23 维特征。"""
    x = np.asarray(raw_x, dtype=np.float32)
    u = x[:, 0:1]
    re = x[:, 1:2]
    ca = x[:, 2:3]
    elastic = x[:, 3:4]
    h_leaf = x[:, 4:5]
    t = x[:, 5:6]
    theta = np.deg2rad(x[:, 6:9])
    d = x[:, 9:10]
    h_cyl = x[:, 10:11]
    length = x[:, 11:12]
    h_soft = x[:, 12:13]
    spacing = x[:, 13:14]
    n_per_column = x[:, 14:15]
    cd_soft = x[:, 15:16]
    cd_cyl = x[:, 16:17]
    eps = np.float32(1e-12)

    parts = [
        np.log10(np.maximum(u, eps)),
        np.log10(np.maximum(re, eps)),
        np.log10(np.maximum(ca, eps)),
        np.log10(np.maximum(elastic, eps)),
        h_leaf,
        t,
        h_leaf / np.maximum(length, eps),
        t / np.maximum(length, eps),
        d / np.maximum(h_cyl, eps),
        h_soft / np.maximum(h_cyl, eps),
        spacing / np.maximum(length, eps),
        n_per_column,
        cd_soft,
        cd_cyl,
        np.sin(theta),
        np.cos(theta),
        np.abs(np.sin(theta)),
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


class BeamPhysics(nn.Module):
    """与上游 ``train_latent_physics_pinn.BeamPhysics`` 逐算子一致的模态悬臂梁层。"""

    def __init__(self, n_quad: int = 32, n_fsi: int = 10, n_modes: int = 5) -> None:
        super().__init__()
        self.n_quad = n_quad
        self.n_fsi = n_fsi
        n_modes = max(1, min(int(n_modes), MAX_BEAM_MODES))
        self.n_modes = n_modes

        exact_lam = (
            1.87510407, 4.69409113, 7.85475744, 10.99554073, 14.13716839,
            17.27875953, 20.42035225, 23.56194490, 26.70353760, 29.84513021,
        )
        exact_sig = (0.734095514, 1.018467319, 0.999224497, 1.000017553, 0.999999205)
        ev_list = [
            exact_lam[n - 1] if n <= len(exact_lam) else (n - 0.5) * math.pi
            for n in range(1, n_modes + 1)
        ]
        sg_list = [
            exact_sig[n - 1] if n <= len(exact_sig) else 1.0
            for n in range(1, n_modes + 1)
        ]
        self.register_buffer("_eigenvalues", torch.tensor(ev_list, dtype=torch.float32))
        self.register_buffer("_sigma_buf", torch.tensor(sg_list, dtype=torch.float32))

        x_np, w_np = leggauss(n_quad)
        xi_np = (x_np + 1.0) * 0.5
        w_np = w_np * 0.5
        self.register_buffer("_xi", torch.from_numpy(xi_np.astype(np.float32)))
        self.register_buffer("_wquad", torch.from_numpy(w_np.astype(np.float32)))

        lam = self._eigenvalues.unsqueeze(-1)
        xi = torch.from_numpy(xi_np.astype(np.float32)).unsqueeze(0)
        arg = lam * xi
        cosh_a, sinh_a = torch.cosh(arg), torch.sinh(arg)
        cos_a, sin_a = torch.cos(arg), torch.sin(arg)
        phi = (cosh_a - cos_a) - self._sigma_buf.unsqueeze(-1) * (sinh_a - sin_a)
        dphi = lam * (
            (torch.sinh(arg) + torch.sin(arg))
            - self._sigma_buf.unsqueeze(-1) * (torch.cosh(arg) - torch.cos(arg))
        )
        m_n = torch.sum(phi ** 2 * self._wquad.unsqueeze(0), dim=1)
        self.register_buffer("_phi", phi)
        self.register_buffer("_dphi", dphi)
        self.register_buffer("_M_n", m_n)
        self.register_buffer("_alpha", torch.tensor(0.25))

    def _solve_beam(self, q_dist: torch.Tensor, ei: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        safe_ei = ei.clamp_min(1e-12)
        wq = self._wquad.unsqueeze(0)
        integrand = q_dist * length * wq
        f_n = (self._phi.unsqueeze(0) * integrand.unsqueeze(1)).sum(dim=-1)
        # 严格保持与上游已训练权重一致的模态刚度公式。
        stiff = safe_ei * (self._eigenvalues / length) ** 4 * self._M_n
        a_n = f_n / (stiff + 1e-30)
        return (1.0 / length) * (a_n @ self._dphi)

    def forward(
        self,
        q0: torch.Tensor,
        ei: torch.Tensor,
        length: torch.Tensor,
        theta0: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        safe_ei = ei.clamp_min(1e-12)
        theta0_safe = theta0.abs() + 1e-10
        q_dist = q0.expand(-1, self.n_quad)
        for _ in range(self.n_fsi):
            dw_dx = self._solve_beam(q_dist, safe_ei, length)
            dw_dx_eff = theta0_safe * torch.tanh(dw_dx / theta0_safe)
            theta_local = theta0 - dw_dx_eff
            s0 = torch.sin(theta0).square() + 1e-10
            sl = torch.sin(theta_local).square() + 1e-10
            q_new = q0 * (sl / s0)
            q_dist = (1.0 - self._alpha) * q_dist + self._alpha * q_new

        w_quad = self._wquad.unsqueeze(0)
        reconf = (torch.sum(q_dist * w_quad, dim=1, keepdim=True) / q0.clamp_min(1e-20)).clamp(0.01, 1.0)
        res_profile = 1.0 - q_dist / q0.clamp_min(1e-20)
        r_n = (self._phi.unsqueeze(0) * (res_profile * w_quad).unsqueeze(1)).sum(dim=-1)
        pde_residual = torch.sqrt(torch.sum(r_n ** 2 / self._M_n.unsqueeze(0), dim=1, keepdim=True))
        return {"reconf": reconf, "pde_residual": pde_residual}


class LatentPhysicsPINN(nn.Module):
    """与上游 ``train_latent_physics_pinn.LatentPhysicsPINN`` 参数键完全一致的推理模型。"""

    def __init__(
        self,
        input_dim: int,
        hidden: int = 128,
        depth: int = 5,
        residual_scale: float = 0.03,
        cd_log_range: float = 1.2,
        shielding_min: float = 0.25,
        shielding_max: float = 1.10,
        reconfiguration_min: float = 0.02,
        reconfiguration_max: float = 1.80,
        column_log_range: float = 0.05,
        beam_enabled: bool = False,
        beam_n_quad: int = 32,
        beam_n_fsi: int = 2,
        beam_n_modes: int = 5,
        e_param_embed: int = 0,
        latent_dim: int = 10,
        param_net_depth: int = 1,
        residual_mlp: int = 0,
        e_shrink: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = input_dim
        for _ in range(depth):
            layers.extend([nn.Linear(last, hidden), nn.SiLU(), nn.LayerNorm(hidden)])
            last = hidden
        self.encoder = nn.Sequential(*layers)
        self.latent_dim = max(10, latent_dim)
        self.head = nn.Linear(hidden, self.latent_dim)
        self.residual_scale = residual_scale
        self.cd_log_range = cd_log_range
        self.shielding_min = shielding_min
        self.shielding_max = shielding_max
        self.reconfiguration_min = reconfiguration_min
        self.reconfiguration_max = reconfiguration_max
        self.column_log_range = column_log_range
        self.beam_enabled = beam_enabled
        if beam_enabled:
            self.beam_physics = BeamPhysics(n_quad=beam_n_quad, n_fsi=beam_n_fsi, n_modes=beam_n_modes)
        self.e_res_bias = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
        with torch.no_grad():
            self.e_res_bias[-1].weight.zero_()
            self.e_res_bias[-1].bias.zero_()
        self.e_param_embed = e_param_embed
        self.e_shrink = e_shrink
        if e_param_embed > 0:
            pn_layers: list[nn.Module] = []
            pn_in = 8
            for _ in range(param_net_depth):
                pn_layers.extend([nn.Linear(pn_in, e_param_embed), nn.Tanh()])
                pn_in = e_param_embed
            pn_layers.append(nn.Linear(pn_in, 6))
            self.param_net = nn.Sequential(*pn_layers)
            with torch.no_grad():
                self.param_net[-1].weight.zero_()
                self.param_net[-1].bias.zero_()
        self.residual_mlp_dim = residual_mlp
        if residual_mlp > 0:
            res_input_dim = self.latent_dim - 9 + 1
            self.res_mlp = nn.Sequential(
                nn.Linear(res_input_dim, residual_mlp), nn.SiLU(),
                nn.Linear(residual_mlp, 1), nn.Tanh(),
            )
            with torch.no_grad():
                self.res_mlp[-2].weight.zero_()
                self.res_mlp[-2].bias.zero_()

    def forward(self, model_x: torch.Tensor, raw_x: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = self.head(self.encoder(model_x))
        u = raw_x[:, 0:1]
        ca = raw_x[:, 2:3]
        elastic = raw_x[:, 3:4]
        h_leaf = raw_x[:, 4:5]
        t = raw_x[:, 5:6]
        theta = torch.deg2rad(raw_x[:, 6:9])
        d = raw_x[:, 9:10]
        h_cyl = raw_x[:, 10:11]
        length = raw_x[:, 11:12]
        n_per_column = raw_x[:, 14:15]
        cd_soft_prior = raw_x[:, 15:16]
        cd_cyl_prior = raw_x[:, 16:17]

        if self.e_param_embed > 0:
            log_e = torch.log10(elastic.clamp_min(1e-10)) - 6.5
            h_norm = h_leaf / 0.02
            theta_input = torch.cat([torch.sin(theta), torch.cos(theta)], dim=1)
            pb = self.param_net(torch.cat([log_e, h_norm, theta_input], dim=1))
            if self.e_shrink > 0:
                centre = torch.full_like(log_e, E_SHRINK_CENTRE - 6.5)
                pb_c = self.param_net(torch.cat([centre, h_norm, theta_input], dim=1))
                pb = (1.0 - self.e_shrink) * pb + self.e_shrink * pb_c
            cd_stem_eff = cd_cyl_prior * torch.exp(self.cd_log_range * torch.tanh(pb[:, 0:1]))
            cd_leaf_eff = cd_soft_prior * torch.exp(self.cd_log_range * torch.tanh(pb[:, 1:2]))
            shielding_coef = self.shielding_min + (self.shielding_max - self.shielding_min) * torch.sigmoid(pb[:, 2:3])
        else:
            cd_stem_eff = cd_cyl_prior * torch.exp(self.cd_log_range * torch.tanh(latent[:, 0:1]))
            cd_leaf_eff = cd_soft_prior * torch.exp(self.cd_log_range * torch.tanh(latent[:, 1:2]))
            shielding_coef = self.shielding_min + (self.shielding_max - self.shielding_min) * torch.sigmoid(latent[:, 2:3])

        if self.beam_enabled:
            second_moment = h_leaf * t ** 3 / 12.0
            ei = elastic * second_moment
            reconf_physics_list: list[torch.Tensor] = []
            for col in range(theta.shape[1]):
                theta_col = theta[:, col:col + 1]
                sin_a = torch.sin(theta_col)
                q0 = 0.5 * RHO_DEFAULT * cd_leaf_eff * h_leaf * (u * sin_a).square()
                beam_out = self.beam_physics(q0, ei, length, theta_col)
                reconf_physics_list.append(beam_out["reconf"])
            reconf_gain = torch.cat(reconf_physics_list, dim=1)
        else:
            reconfiguration_factor = self.reconfiguration_min + (
                self.reconfiguration_max - self.reconfiguration_min
            ) * torch.sigmoid(latent[:, 3:4])
            reconf_gain = (reconfiguration_factor * (1.0 + 0.3 * torch.tanh(latent[:, 7:8]))).expand(-1, 3)

        if self.e_param_embed > 0:
            column_correction = torch.exp(self.column_log_range * torch.tanh(pb[:, 3:6]))
        else:
            column_correction = torch.exp(self.column_log_range * torch.tanh(latent[:, 4:7]))

        q = 0.5 * RHO_DEFAULT * u.square()
        f_stem = q * cd_stem_eff * d * h_cyl
        sin_theta = torch.sin(theta)
        angle_projection = (sin_theta.abs() * sin_theta).abs().clamp_min(1e-6)
        f_leaf_cols_base = (
            q * cd_leaf_eff * h_leaf * length * n_per_column * angle_projection * column_correction * reconf_gain
        )
        if f_leaf_cols_base.shape[1] >= 2:
            f_leaf_cols = torch.cat(
                [f_leaf_cols_base[:, :1], f_leaf_cols_base[:, 1:2] * shielding_coef, f_leaf_cols_base[:, 2:]],
                dim=1,
            )
        else:
            f_leaf_cols = f_leaf_cols_base
        f_leaf = f_leaf_cols.sum(dim=1, keepdim=True)
        f_physics = f_stem + f_leaf
        log_e_norm = torch.log10(elastic.clamp_min(1e-10)) - 6.5
        e_bias = self.e_res_bias(log_e_norm)
        if self.residual_mlp_dim > 0:
            res_input = torch.cat([latent[:, 9:], e_bias], dim=1)
            residual = self.residual_scale * f_physics.detach().clamp_min(1e-6) * self.res_mlp(res_input)
        else:
            residual = self.residual_scale * f_physics.detach().clamp_min(1e-6) * torch.tanh(latent[:, 9:10] + e_bias)
        force = f_physics + residual
        return {"force": force, "F_physics": f_physics, "F_residual": residual, "F_stem": f_stem, "F_leaf": f_leaf}


@lru_cache(maxsize=MODEL_CACHE_SIZE)
def _load_latent_physics_pinn(checkpoint_path: str, expected_sha256: str) -> tuple[LatentPhysicsPINN, np.ndarray, np.ndarray]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 LatentPhysicsPINN 权重文件：{path}")
    actual_sha = file_sha256(path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"LatentPhysicsPINN 权重 sha256 不匹配：期望 {expected_sha256}，实际 {actual_sha}。"
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt or "meta" not in ckpt:
        raise ValueError(f"LatentPhysicsPINN 权重缺少 model_state 或 meta：{path}")
    meta = ckpt["meta"]
    args = meta["args"]
    norm = meta["normalization"]
    mean = np.asarray(norm["feature_mean"], dtype=np.float32).reshape(1, -1)
    std = np.asarray(norm["feature_std"], dtype=np.float32).reshape(1, -1)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)

    model = LatentPhysicsPINN(
        input_dim=mean.shape[1],
        hidden=int(args["hidden"]),
        depth=int(args["depth"]),
        residual_scale=float(args["residual_scale"]),
        cd_log_range=float(args["cd_log_range"]),
        shielding_min=float(args["shielding_min"]),
        shielding_max=float(args["shielding_max"]),
        reconfiguration_min=float(args["reconfiguration_min"]),
        reconfiguration_max=float(args["reconfiguration_max"]),
        column_log_range=float(args["column_log_range"]),
        beam_enabled=bool(args["beam_enabled"]),
        beam_n_quad=int(args["beam_n_quad"]),
        beam_n_fsi=int(args["beam_n_fsi"]),
        beam_n_modes=int(args["beam_n_modes"]),
        e_param_embed=int(args["e_param_embed"]),
        latent_dim=int(args.get("latent_dim", 10)),
        param_net_depth=int(args.get("param_net_depth", 1)),
        residual_mlp=int(args.get("residual_mlp", 0)),
        e_shrink=float(args.get("e_shrink", 0.0)),
    )
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, mean, std


def predict_latent_physics_pinn_force(
    *,
    checkpoint_path: str,
    checkpoint_sha256: str,
    flow_velocity_m_s: float,
    young_modulus_pa: float,
    cylinder_diameter_m: float,
    cylinder_height_m: float,
    blade_length_m: float,
    blade_thickness_m: float,
    blade_height_m: float,
    blades_per_column: int,
    initial_angles_deg: tuple[float, float, float],
    water_density_kg_m3: float,
    blade_drag_coefficient: float,
    cylinder_drag_coefficient: float,
    blade_covered_height_m: float,
    blade_spacing_m: float,
    dynamic_viscosity_pa_s: float,
) -> float:
    """使用 ``LatentPhysicsPINN`` 计算单株总阻力（N）。"""
    if flow_velocity_m_s == 0.0:
        return 0.0
    model, mean, std = _load_latent_physics_pinn(checkpoint_path, checkpoint_sha256)
    raw = build_raw_input_17(
        flow_velocity_m_s=flow_velocity_m_s,
        young_modulus_pa=young_modulus_pa,
        cylinder_diameter_m=cylinder_diameter_m,
        cylinder_height_m=cylinder_height_m,
        blade_length_m=blade_length_m,
        blade_thickness_m=blade_thickness_m,
        blade_height_m=blade_height_m,
        blades_per_column=blades_per_column,
        initial_angles_deg=initial_angles_deg,
        water_density_kg_m3=water_density_kg_m3,
        blade_drag_coefficient=blade_drag_coefficient,
        cylinder_drag_coefficient=cylinder_drag_coefficient,
        blade_covered_height_m=blade_covered_height_m,
        blade_spacing_m=blade_spacing_m,
        dynamic_viscosity_pa_s=dynamic_viscosity_pa_s,
        dtype=np.float32,
    )
    feats = build_latent_physics_features(raw)
    model_x = ((feats - mean) / std).astype(np.float32)
    with torch.no_grad():
        out = model(torch.from_numpy(model_x), torch.from_numpy(raw))
    force = float(out["force"].item())
    if not math.isfinite(force) or force < 0.0:
        raise FloatingPointError(f"LatentPhysicsPINN 返回了非法阻力值：{force!r}。")
    return force


# ---------------------------------------------------------------------------
# 2. LatentDragPhysics + ClosureModel (latent_science_20261013_followup)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeamConfig:
    n_modes: int = 5
    n_quad: int = 32
    tolerance: float = 1e-9
    max_newton: int = 40
    rho: float = 1000.0
    continuation_ratio: float = 1.6
    initial_load: float = 0.25


def _jacobi_basis(x: np.ndarray, modes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=np.float64)
    z, _ = leggauss(max(32, modes + 4))
    p, dp, ddp = [], [], []
    for n in range(modes):
        samples = ((1.0 - z) / 2.0) ** 2 * np.sqrt(2 * n + 5) * eval_jacobi(n, 4, 0, z)
        coeff = legfit(z, samples, n + 2)
        integ = legint(coeff) * 0.5
        p.append(legval(2.0 * x_arr - 1.0, integ) - legval(-1.0, integ))
        dp.append(legval(2.0 * x_arr - 1.0, coeff))
        ddp.append(2.0 * legval(2.0 * x_arr - 1.0, legder(coeff)))
    return np.stack(p, -1), np.stack(dp, -1), np.stack(ddp, -1)


def _integration_matrix(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    q = len(x)
    v = legvander(2.0 * x - 1.0, q - 1)
    ints = np.empty((q, q), dtype=np.float64)
    for k in range(q):
        c = np.zeros(k + 1, dtype=np.float64)
        c[k] = 1.0
        ic = legint(c)
        ints[:, k] = 0.5 * (legval(2.0 * x - 1.0, ic) - legval(-1.0, ic))
    return (ints * (2.0 * np.arange(q) + 1.0)) @ (v.T * w)


class EquilibriumError(RuntimeError):
    """有限转角悬臂梁牛顿平衡求解未收敛时抛出。"""


class LatentDragPhysics(nn.Module):
    """与上游 ``latent_closure.LatentDragPhysics`` 逐算子一致的 float64 有限转角悬臂梁求解器。"""

    def __init__(self, config: BeamConfig | None = None) -> None:
        super().__init__()
        self.config = config or BeamConfig()
        c = self.config
        if c.n_modes < 1 or c.n_quad < 2 * c.n_modes or c.tolerance <= 0:
            raise ValueError("Invalid beam discretization/tolerance")
        z, w = leggauss(c.n_quad)
        x, w = (z + 1.0) / 2.0, w / 2.0
        p, dp, _ = _jacobi_basis(x, c.n_modes)
        buffers = {
            "xi": x,
            "weights": w,
            "psi": p,
            "dpsi": dp,
            "cumulative": _integration_matrix(x, w),
            "stiffness": dp.T @ (w[:, None] * dp),
            "psi_tip": _jacobi_basis(np.array([1.0]), c.n_modes)[0][0],
        }
        for name, value in buffers.items():
            self.register_buffer(name, torch.tensor(value, dtype=torch.float64))

    def get_extra_state(self) -> dict[str, Any]:
        return {"config": asdict(self.config), "PHYSICS_VERSION": LATENT_DRAG_PHYSICS_VERSION}

    def set_extra_state(self, state: Any) -> None:
        if state != self.get_extra_state():
            raise ValueError("Checkpoint physics version/config mismatch; instantiate saved BeamConfig first")

    def _residual(
        self,
        b: torch.Tensor,
        theta0: torch.Tensor,
        load: torch.Tensor,
        jacobian: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        theta = theta0[:, None] + b @ self.psi.T
        s, c = torch.sin(theta), torch.cos(theta)
        n = torch.stack((-s, c), dim=-1)
        t = torch.stack((c, s), dim=-1)
        g = (-s * s.abs())[..., None] * n
        v = torch.einsum("qr,brd,rn->bqnd", self.cumulative, n, self.psi)
        q = torch.einsum("q,bqd,bqnd->bn", self.weights, g, v)
        residual = b @ self.stiffness.T - load[:, None] * q
        if not jacobian:
            return residual
        dg = (-2.0 * s.abs() * c)[..., None] * n + (s * s.abs())[..., None] * t
        part1 = torch.einsum("q,bqd,qj,bqnd->bnj", self.weights, dg, self.psi, v)
        downstream = torch.einsum("qr,q,bqd->brd", self.cumulative, self.weights, g)
        part2 = -torch.einsum("brd,brd,rn,rj->bnj", downstream, t, self.psi, self.psi)
        jac = self.stiffness[None] - load[:, None, None] * (part1 + part2)
        return residual, jac

    @torch.no_grad()
    def _solve(self, theta0: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        b = torch.zeros((len(load), self.config.n_modes), dtype=load.dtype, device=load.device)
        if not len(load):
            return b
        maximum = float(load.max())
        stages = [0.0] if maximum == 0.0 else [min(maximum, self.config.initial_load)]
        while stages[-1] < maximum:
            stages.append(min(maximum, stages[-1] * self.config.continuation_ratio))
        for cap in stages:
            a = load.clamp_max(cap)
            converged = False
            for _ in range(self.config.max_newton):
                r, j = self._residual(b, theta0, a)
                norm = r.abs().amax(dim=1)
                active = norm > self.config.tolerance
                if not bool(active.any()):
                    converged = True
                    break
                try:
                    step = torch.linalg.solve(j, r[..., None]).squeeze(-1)
                except RuntimeError as exc:
                    raise EquilibriumError(f"Singular Newton Jacobian at load cap {cap}") from exc
                scale = torch.ones_like(load)
                accepted = ~active
                candidate = b.clone()
                for _ in range(24):
                    trial = b - scale[:, None] * step
                    nr = self._residual(trial, theta0, a, False).abs().amax(dim=1)
                    ok = (~accepted) & (nr < norm * (1.0 - 1e-4 * scale))
                    candidate[ok] = trial[ok]
                    accepted |= ok
                    if bool(accepted.all()):
                        break
                    scale[~accepted] *= 0.5
                if not bool(accepted.all()):
                    bad = torch.where(~accepted)[0].tolist()
                    raise EquilibriumError(f"Newton line search failed: cap={cap}, rows={bad}")
                b = candidate
            if not converged:
                r = self._residual(b, theta0, a, False)
                if float(r.abs().max()) > self.config.tolerance:
                    raise EquilibriumError(f"Newton limit: cap={cap}, max_residual={float(r.abs().max())}")
        return b

    def forward(
        self,
        raw_x: torch.Tensor,
        multiplier: torch.Tensor | None = None,
        frozen_shape: bool = False,
    ) -> dict[str, torch.Tensor]:
        if raw_x.ndim != 2 or raw_x.shape[1] != 17 or raw_x.dtype != torch.float64:
            raise ValueError("raw_x must be float64 [N,17]")
        m = torch.ones_like(raw_x[:, 0:1]) if multiplier is None else multiplier
        if not bool(torch.isfinite(raw_x).all()) or not bool(torch.isfinite(m).all()) or bool((m <= 0).any()):
            raise ValueError("Inputs must be finite; multiplier strictly positive")
        u, elastic, h, t, length, nc = [raw_x[:, i:i + 1] for i in (0, 3, 4, 5, 11, 14)]
        theta0 = torch.deg2rad(raw_x[:, 6:9]).reshape(-1)
        ei = elastic * h * t ** 3 / 12.0
        qref = self.config.rho * h * u ** 2
        mshape = torch.ones_like(m) if frozen_shape else m
        load = (qref * mshape * length ** 3 / ei).expand(-1, 3).reshape(-1)
        b = self._solve(theta0.detach(), load.detach())
        theta = theta0[:, None] + b @ self.psi.T
        cols = (torch.sin(theta).abs() ** 3 @ self.weights).reshape(-1, 3) * qref * m * length * nc
        stem = 0.5 * self.config.rho * u ** 2 * 1.2 * raw_x[:, 9:10] * raw_x[:, 10:11]
        leaf = cols.sum(dim=1, keepdim=True)
        return {"force": stem + leaf, "stem": stem, "leaf": leaf, "columns": cols}


def _closure_features(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(raw, dtype=np.float64)
    re = 1000.0 * x[:, 0] * x[:, 9] / 1e-3
    ca = 6.0 * 1000.0 * 2.0 * x[:, 0] ** 2 * x[:, 11] ** 3 / (x[:, 3] * x[:, 5] ** 3)
    z = np.column_stack((
        np.log10(np.maximum(re, 1e-12)),
        np.log10(np.maximum(ca, 1e-12)),
        x[:, 4] / x[:, 11],
        x[:, 5] / x[:, 11],
        x[:, 13] / x[:, 11],
    ))
    theta = np.deg2rad(x[:, 6:9])
    sin2 = np.sin(theta) ** 2
    pair = np.stack((
        np.sin(theta[:, 0] - theta[:, 1]) ** 2,
        np.sin(theta[:, 0] - theta[:, 2]) ** 2,
        np.sin(theta[:, 1] - theta[:, 2]) ** 2,
    ), axis=1)
    angle_inv = np.column_stack((sin2.mean(axis=1), sin2.std(axis=1), pair.mean(axis=1)))
    ann = np.column_stack((z, np.sin(theta), np.cos(theta)))
    angle = np.column_stack((z, angle_inv))
    return z, ann, angle


class ClosureModel(nn.Module):
    """与上游 ``run_followup.ClosureModel`` 参数键及前向完全一致的推理模型。"""

    def __init__(self, arm: str, norm: dict[str, Any], config: dict[str, Any], seed: int) -> None:
        super().__init__()
        if arm not in LATENT_DRAG_ARMS:
            raise ValueError(f"不支持的 LatentDragPhysics arm：{arm!r}")
        self.arm = arm
        self.norm = norm
        self.config = config
        self.seed = int(seed)
        self.physics = LatentDragPhysics(config=BeamConfig(**config)).double()
        if arm == "plain_ann":
            spec = norm["ann"]
        elif arm.startswith("angle_"):
            spec = norm["angle"]
        else:
            spec = norm["closure"]
        self.register_buffer("mean", torch.tensor(spec["mean"], dtype=torch.float64))
        self.register_buffer("std", torch.tensor(spec["std"], dtype=torch.float64))
        if arm in ("scalar_load", "output_gain"):
            self.g = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        elif arm in LATENT_DRAG_TRAINABLE_ARMS:
            n = len(spec["mean"])
            self.net = nn.Sequential(
                nn.Linear(n, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
            ).double()
            if arm != "plain_ann":
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw_x: torch.Tensor) -> dict[str, torch.Tensor]:
        if raw_x.dtype != torch.float64 or raw_x.device.type != "cpu":
            raise ValueError("CPU float64 inputs required")
        z, ann, angle = _closure_features(raw_x.detach().numpy())
        if self.arm == "plain_ann":
            value = torch.as_tensor(ann, dtype=torch.float64)
            g = self.net((value - self.mean) / self.std)
            return {
                "force": torch.nn.functional.softplus(g) * self.norm["force_scale"],
                "multiplier": torch.ones_like(g),
            }
        if self.arm.startswith("angle_"):
            g = self.net((torch.as_tensor(angle, dtype=torch.float64) - self.mean) / self.std)
        elif self.arm in ("neural_frozen", "neural_coupled"):
            g = self.net((torch.as_tensor(z, dtype=torch.float64) - self.mean) / self.std)
        elif self.arm in ("scalar_load", "output_gain"):
            g = self.g.expand(len(raw_x), 1)
        else:
            g = raw_x.new_zeros((len(raw_x), 1))
        multiplier = torch.exp(math.log(2.0) * torch.tanh(g))
        if self.arm in ("fixed_physics", "output_gain", "neural_frozen", "angle_frozen"):
            result = self.physics(raw_x)
            if self.arm == "output_gain":
                result["force"] = result["force"] * multiplier
            elif self.arm in ("neural_frozen", "angle_frozen"):
                result["leaf"] = result["leaf"] * multiplier
                result["columns"] = result["columns"] * multiplier
                result["force"] = result["stem"] + result["leaf"]
        else:
            result = self.physics(raw_x, multiplier=multiplier, frozen_shape=False)
        result["multiplier"] = multiplier
        return result


@lru_cache(maxsize=MODEL_CACHE_SIZE)
def _load_latent_drag_physics(checkpoint_path: str, expected_sha256: str) -> ClosureModel:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 LatentDragPhysics 权重文件：{path}")
    actual_sha = file_sha256(path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"LatentDragPhysics 权重 sha256 不匹配：期望 {expected_sha256}，实际 {actual_sha}。"
        )
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"LatentDragPhysics 权重格式无效：{path}")
    if ckpt.get("format_version") != LATENT_DRAG_FORMAT_VERSION:
        raise ValueError(f"LatentDragPhysics checkpoint format_version 不匹配：{ckpt.get('format_version')!r}")
    if ckpt.get("physics_version") != LATENT_DRAG_PHYSICS_VERSION:
        raise ValueError(f"LatentDragPhysics checkpoint physics_version 不匹配：{ckpt.get('physics_version')!r}")
    if ckpt.get("feature_schema_version") != LATENT_DRAG_FEATURE_SCHEMA_VERSION:
        raise ValueError(
            f"LatentDragPhysics checkpoint feature_schema_version 不匹配：{ckpt.get('feature_schema_version')!r}"
        )
    if ckpt.get("architecture") != LATENT_DRAG_MODEL_SPEC:
        raise ValueError("LatentDragPhysics checkpoint architecture 规格不匹配。")
    physics_cfg = ckpt["physics_config"]
    if asdict(BeamConfig(**physics_cfg)) != physics_cfg:
        raise ValueError("LatentDragPhysics checkpoint physics_config 字段不完整。")
    model = ClosureModel(ckpt["arm"], ckpt["normalization"], physics_cfg, int(ckpt["seed"])).double()
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != ckpt["num_parameters"]:
        raise ValueError("LatentDragPhysics checkpoint 参数量不一致。")
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model


def predict_latent_drag_physics_force(
    *,
    checkpoint_path: str,
    checkpoint_sha256: str,
    flow_velocity_m_s: float,
    young_modulus_pa: float,
    cylinder_diameter_m: float,
    cylinder_height_m: float,
    blade_length_m: float,
    blade_thickness_m: float,
    blade_height_m: float,
    blades_per_column: int,
    initial_angles_deg: tuple[float, float, float],
    water_density_kg_m3: float,
    blade_drag_coefficient: float,
    cylinder_drag_coefficient: float,
    blade_covered_height_m: float,
    blade_spacing_m: float,
    dynamic_viscosity_pa_s: float,
) -> float:
    """使用 ``LatentDragPhysics + ClosureModel`` 计算单株总阻力（N）。"""
    if flow_velocity_m_s == 0.0:
        return 0.0
    model = _load_latent_drag_physics(checkpoint_path, checkpoint_sha256)
    raw = build_raw_input_17(
        flow_velocity_m_s=flow_velocity_m_s,
        young_modulus_pa=young_modulus_pa,
        cylinder_diameter_m=cylinder_diameter_m,
        cylinder_height_m=cylinder_height_m,
        blade_length_m=blade_length_m,
        blade_thickness_m=blade_thickness_m,
        blade_height_m=blade_height_m,
        blades_per_column=blades_per_column,
        initial_angles_deg=initial_angles_deg,
        water_density_kg_m3=water_density_kg_m3,
        blade_drag_coefficient=blade_drag_coefficient,
        cylinder_drag_coefficient=cylinder_drag_coefficient,
        blade_covered_height_m=blade_covered_height_m,
        blade_spacing_m=blade_spacing_m,
        dynamic_viscosity_pa_s=dynamic_viscosity_pa_s,
        dtype=np.float64,
    )
    with torch.no_grad():
        out = model(torch.from_numpy(raw))
    force = float(out["force"].item())
    if not math.isfinite(force) or force < 0.0:
        raise FloatingPointError(f"LatentDragPhysics 返回了非法阻力值：{force!r}。")
    return force
