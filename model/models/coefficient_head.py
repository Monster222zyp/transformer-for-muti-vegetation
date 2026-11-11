"""共享逐株标量输出头，由 HydroTransformer 决定标量表示系数还是直接力。"""

from torch import Tensor, nn


DEFAULT_HEAD_HIDDEN_DIM = 128  # 每株输出 MLP 的隐藏维度；保留既有参数形状。


class CoefficientHead(nn.Module):
    """所有植物共享的 ``d_model → hidden_dim → 1`` 标量头。

    最后一层采用全零初始化，使模型初始时 ``log(c_i)=0``、``c_i=1``，对应“尚未
    学到耦合作用”的物理先验。直接力模式将同一标量交给 Softplus 得到 N 单位的力。
    名称继续保留 CoefficientHead，以兼容已有 checkpoint 中的参数键名。
    """

    def __init__(self, d_model: int, hidden_dim: int = DEFAULT_HEAD_HIDDEN_DIM) -> None:
        """d_model 为逐株特征维度；hidden_dim 为标量头的中间维度。"""
        super().__init__()
        # 每株使用相同的两层 MLP；零初始化末层使两种模式都有确定的起始输出。
        self.hidden = nn.Linear(d_model, hidden_dim)
        self.activation = nn.SiLU()
        self.output = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """hidden_states 为 [B,N,d_model]；返回未经激活的逐株标量 [B,N]。"""

        return self.output(self.activation(self.hidden(hidden_states))).squeeze(-1)

