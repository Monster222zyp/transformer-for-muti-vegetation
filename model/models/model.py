"""完整 HydroTransformer 模型。"""

from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional, Union

import torch
from torch import Tensor, nn

from .attention import (
    DEFAULT_DIRECTIONAL_ATTENTION_MODE,
    DEFAULT_DIRECTIONAL_SOFT_ACTIVATION,
    DEFAULT_DIRECTIONAL_SOFT_STRENGTH,
    DEFAULT_DIRECTIONAL_TOLERANCE,
    DEFAULT_USE_GATED_ATTENTION,
    DEFAULT_USE_QUEST,
)
from .coefficient_head import CoefficientHead
from .conditional_norm import DEFAULT_USE_DERF
from .global_encoder import GlobalEncoder
from .plant_encoder import (
    DEFAULT_PLANT_ENCODER_HIDDEN_DIM, DEFAULT_STIFFNESS_REFERENCE_NM2, PlantEncoder,
)
from .transformer_block import HydroTransformerBlock


# 缺省继续预测无量纲系数，保证旧配置和已有 v6 权重保持原来的物理含义。
DEFAULT_PREDICT_COEFFICIENT = True
DEFAULT_SHARED_COEFFICIENT = False  # 开启后，每个样本仅由流速和共同角度生成一个系数。
# 训练配置、旧 checkpoint 和批量消融共用缺省值；三项都关闭时保留原模型。
MODERN_COMPONENT_DEFAULTS = {
    "use_gated_attention": DEFAULT_USE_GATED_ATTENTION,
    "use_quest": DEFAULT_USE_QUEST,
    "use_derf": DEFAULT_USE_DERF,
}


@dataclass(frozen=True)
class HydroTransformerConfig:
    """HydroTransformer 的可序列化配置。

    默认值对应项目确认的第一版：256 维、8 heads、4 blocks、1024 维 FFN。
    布尔开关允许独立比较 RoPE、relative Value、全局条件路径和三个新增组件；
    directional attention 字段控制下游 source 到上游 target 的消息约束。
    """

    global_input_dim: int = 3
    global_hidden_dim: int = 64
    plant_encoder_hidden_dim: int = DEFAULT_PLANT_ENCODER_HIDDEN_DIM
    stiffness_reference_nm2: float = DEFAULT_STIFFNESS_REFERENCE_NM2
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.05
    relative_hidden_dim: int = 64
    coefficient_hidden_dim: int = 128
    rope_base: float = 10_000.0
    log_coefficient_min: float = -5.0
    log_coefficient_max: float = 5.0
    predict_coefficient: bool = DEFAULT_PREDICT_COEFFICIENT
    use_rope: bool = True
    use_relative_value: bool = True
    use_conditional_layernorm: bool = True
    condition_value_on_global: bool = True
    condition_relative_value_on_global: bool = True
    directional_attention_mode: str = DEFAULT_DIRECTIONAL_ATTENTION_MODE
    directional_soft_activation: str = DEFAULT_DIRECTIONAL_SOFT_ACTIVATION
    directional_soft_strength: float = DEFAULT_DIRECTIONAL_SOFT_STRENGTH
    directional_tolerance: float = DEFAULT_DIRECTIONAL_TOLERANCE
    use_gated_attention: bool = DEFAULT_USE_GATED_ATTENTION  # 逐头缩放聚合后的注意力输出。
    use_quest: bool = DEFAULT_USE_QUEST  # 使用单位长度 Key 计算注意力分数。
    use_derf: bool = DEFAULT_USE_DERF  # 用逐元素 Derf 替换 LayerNorm。
    shared_coefficient: bool = DEFAULT_SHARED_COEFFICIENT


class HydroTransformer(nn.Module):
    """预测逐株阻力及总阻力，可选择系数乘传统单株力或直接预测力。

    参数:
        config: ``HydroTransformerConfig``；省略时使用项目默认配置。
        **overrides: 按字段名覆盖配置，方便测试和命令行构造小模型。

    注意:
        若同时给出 ``config`` 和 ``overrides``，overrides 优先。这种接口既适合训练脚本
        从 YAML 展开参数，也适合直接传入一个已保存的配置对象。
    """

    def __init__(
        self,
        config: Optional[HydroTransformerConfig] = None,
        **overrides: Union[int, float, bool, str],
    ) -> None:
        super().__init__()
        base_values = asdict(config or HydroTransformerConfig())
        valid_names = {field.name for field in fields(HydroTransformerConfig)}
        unknown_names = set(overrides) - valid_names
        if unknown_names:
            raise TypeError(f"未知 HydroTransformer 配置项: {sorted(unknown_names)}")
        base_values.update(overrides)
        self.config = HydroTransformerConfig(**base_values)
        cfg = self.config

        # 必须显式使用布尔值；字符串 "false" 在 Python 中也为真，不能接受。
        for name in ("predict_coefficient", "shared_coefficient", *MODERN_COMPONENT_DEFAULTS):
            if not isinstance(getattr(cfg, name), bool):
                raise ValueError(f"{name} 必须是布尔值 true 或 false。")
        if cfg.shared_coefficient and not cfg.predict_coefficient:
            raise ValueError("共享系数要求 predict_coefficient=true。")
        if cfg.n_layers < 1:
            raise ValueError("n_layers 必须至少为 1。")
        if cfg.log_coefficient_min >= cfg.log_coefficient_max:
            raise ValueError("log_coefficient_min 必须小于 log_coefficient_max。")

        if cfg.global_input_dim not in (3, 5, 7):
            raise ValueError("global_input_dim 必须为 3、5 或 7；额外通道为角度谐波。")
        # 角度和实测 EI 通过共享 MLP 得到逐株 Token；不再复制同一个可学习向量。
        if not cfg.shared_coefficient:
            self.plant_encoder = PlantEncoder(
                cfg.d_model, cfg.plant_encoder_hidden_dim, cfg.stiffness_reference_nm2
            )
        self.global_encoder = GlobalEncoder(
            cfg.global_input_dim, cfg.global_hidden_dim, cfg.d_model
        )
        self.blocks = nn.ModuleList(
            [
                HydroTransformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    ffn_dim=cfg.ffn_dim,
                    dropout=cfg.dropout,
                    condition_dim=cfg.d_model,
                    relative_hidden_dim=cfg.relative_hidden_dim,
                    use_rope=cfg.use_rope,
                    use_relative_value=cfg.use_relative_value,
                    use_conditional_layernorm=cfg.use_conditional_layernorm,
                    condition_value_on_global=cfg.condition_value_on_global,
                    condition_relative_value_on_global=cfg.condition_relative_value_on_global,
                    rope_base=cfg.rope_base,
                    directional_attention_mode=cfg.directional_attention_mode,
                    directional_soft_activation=cfg.directional_soft_activation,
                    directional_soft_strength=cfg.directional_soft_strength,
                    directional_tolerance=cfg.directional_tolerance,
                    use_gated_attention=cfg.use_gated_attention,
                    use_quest=cfg.use_quest,
                    use_derf=cfg.use_derf,
                )
                for _ in range(0 if cfg.shared_coefficient else cfg.n_layers)
            ]
        )
        # 两种模式复用同一个逐株标量头，保留参数名和形状以兼容旧系数模型权重。
        # 标量的含义由 forward 决定：系数模式是 log(c)，直接力模式是力的未激活值。
        self.coefficient_head = CoefficientHead(cfg.d_model, cfg.coefficient_hidden_dim)

    def _validate_inputs(
        self,
        positions: Tensor,
        single_drag: Tensor | None,
        global_features: Tensor,
        plant_mask: Tensor,
    ) -> None:
        """在矩阵运算前报告容易理解的输入形状和类型错误。"""

        if positions.ndim != 3 or positions.shape[-1] != 2:
            raise ValueError("positions 必须是 [B,N,2]。")
        expected_plant_shape = positions.shape[:2]
        if plant_mask.shape != expected_plant_shape or plant_mask.dtype != torch.bool:
            raise ValueError("plant_mask 必须是与 positions 对齐的 bool 张量 [B,N]。")
        if global_features.shape != (positions.shape[0], 3):
            raise ValueError("global_features 必须是 [B,3]，顺序为标准化流速、sin角度、cos角度。")
        if not torch.isfinite(global_features).all():
            raise ValueError("global_features 必须为有限数值。")

        # 只有系数模式读取传统单株力；直接力模式允许 None 或数据层的零占位张量。
        if self.config.predict_coefficient:
            if single_drag is None or single_drag.shape != expected_plant_shape:
                raise ValueError("single_drag 必须是 [B,N]，并与 positions 对齐。")
            if not torch.isfinite(single_drag).all() or torch.any(single_drag[plant_mask] <= 0):
                raise ValueError("有效水草的 single_drag 必须为有限正数且大于 0。")
            if torch.any(single_drag[~plant_mask] != 0):
                raise ValueError("padding 位置的 single_drag 必须为 0。")

    def forward(
        self,
        positions: Tensor,
        single_drag: Tensor | None,
        global_features: Tensor,
        plant_mask: Tensor,
        return_attention: bool = False,
        *,
        plant_angles: Tensor | None = None,
        plant_stiffness: Tensor | None = None,
    ) -> Dict[str, Union[Tensor, List[Tensor]]]:
        """执行总阻力预测。

        参数:
            positions: ``[B,N,2]``，有效植物的二维无量纲坐标。
            single_drag: ``[B,N]``，传统孤立单株阻力（N）；系数模式必填且 padding
                为 0。直接力模式忽略该参数，可传入 None 或全零张量。
            global_features: ``[B,3]``，标准化流速、共同角度的 sin 和 cos。
            plant_mask: ``[B,N]`` bool；``True`` 代表真实植物。
            return_attention: 是否额外返回每一层的 attention 权重。
            plant_angles: ``[B,N]``，每株的转盘角（degree），作为关键词传入。
            plant_stiffness: ``[B,N]``，每株实测 EI（N·m²），作为关键词传入。

        返回:
            两种模式均包含 ``total_drag [B]`` 和 ``plant_drag [B,N]``（单位 N）；
            系数模式另含 ``coefficient [B,N]`` 和 ``log_coefficient [B,N]``。
            启用 ``return_attention`` 时还包含长度等于
            实际运行的 block 数（共享系数模式为零）的 ``attention`` 列表，每项形状为 ``[B,H,N,N]``。
        """

        self._validate_inputs(positions, single_drag, global_features, plant_mask)
        mask_as_float = plant_mask.to(dtype=positions.dtype)
        # 原始数据契约不变；按需加入二倍角、三倍角的正弦和余弦，无须重做标准化。
        if self.config.global_input_dim > 3:
            sine, cosine = global_features[:, 1:2], global_features[:, 2:3]
            double_sine, double_cosine = 2 * sine * cosine, cosine.square() - sine.square()
            channels = [global_features, double_sine, double_cosine]
            if self.config.global_input_dim == 7:
                channels.extend([double_sine * cosine + double_cosine * sine,
                                 double_cosine * cosine - double_sine * sine])
            global_features = torch.cat(channels, dim=-1)
        condition = self.global_encoder(global_features)

        collected_attention: List[Tensor] = []
        if self.config.shared_coefficient:
            # 每条样本先生成一个 log(c)，再沿水草维度展开；填充位置在下方统一清零。
            raw_output = self.coefficient_head(condition).unsqueeze(-1).expand_as(plant_mask)
        else:
            if plant_angles is None or plant_stiffness is None:
                raise ValueError("新模型需要 plant_angles 和 plant_stiffness，不能使用旧共享 Token 输入。")
            if plant_angles.shape != plant_mask.shape or plant_stiffness.shape != plant_mask.shape:
                raise ValueError("plant_angles 和 plant_stiffness 必须与 positions 对齐为 [B,N]。")

            # 起始向量直接包含每株角度和 EI；几何仍由位置注意力机制读取。
            hidden_states = self.plant_encoder(plant_angles, plant_stiffness, plant_mask)
            for block in self.blocks:
                if return_attention:
                    hidden_states, attention = block(
                        hidden_states,
                        positions,
                        condition,
                        plant_mask,
                        return_attention=True,
                    )
                    collected_attention.append(attention)
                else:
                    hidden_states = block(
                        hidden_states,
                        positions,
                        condition,
                        plant_mask,
                        return_attention=False,
                    )

            raw_output = self.coefficient_head(hidden_states)
        outputs: Dict[str, Union[Tensor, List[Tensor]]] = {}
        if self.config.predict_coefficient:
            # 原模式仍以 exp(log(c)) 保证系数为正，再乘传统单株力；截断范围只约束系数。
            log_coefficient = raw_output.clamp(
                min=self.config.log_coefficient_min,
                max=self.config.log_coefficient_max,
            )
            coefficient = torch.exp(log_coefficient) * mask_as_float
            outputs["coefficient"] = coefficient
            outputs["log_coefficient"] = log_coefficient * mask_as_float
            plant_drag = coefficient * single_drag * mask_as_float
        else:
            # Softplus 平滑地把任意实数转换成非负力（N），无需传统求解器或系数乘法。
            # 不复用 log(c) 的截断范围，避免给直接预测的力强加不合理的数值上限。
            plant_drag = nn.functional.softplus(raw_output) * mask_as_float

        # 动态 padding 位置的力恒为零，总阻力始终是全部真实植株的力之和。
        outputs["plant_drag"] = plant_drag
        outputs["total_drag"] = plant_drag.sum(dim=1)
        if return_attention:
            outputs["attention"] = collected_attention
        return outputs
