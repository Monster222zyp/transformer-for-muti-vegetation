# 模型配置、角度/EI 编码与物理默认力

`base.yaml` 决定运行模式、数据路径、网络和训练参数。`model.predict_coefficient` 默认为 `true`，预测系数并乘传统单株力；设为 `false` 时直接预测逐株力（N）并求和。只有系数模式使用 `physical.yaml`，通过 `data.physics_config_path` 指定。训练入口是 `python -m model.train`，评估入口是 `python -m model.evaluate`。

```yaml
model:
  # false 直接预测力；true 恢复原有的 c 系数模式。
  predict_coefficient: false
data:
  # 直接力模式完全忽略此字段，可以为 null。
  physics_config_path: null
```

开关必须使用 YAML 布尔值 `true/false`，不能写字符串 `"false"`、数字或 `null`。关闭后训练、镜像增强、评估和逐株解释均不加载物理配置、不调用传统求解器。逐株输出经 Softplus（平滑转换为非负数的函数）得到 N 单位的力；总力是有效植株的力之和，补齐位置为零。角度、EI、流速、位置仍进入网络，训练目标仍为实验总力。

直接力结果写入 `*_plant_forces.csv` 的 `predicted_plant_drag` 列；依赖传统力的 `C`（总力与孤立单株力之和的比值）字段留空，C 误差指标记为 NaN，基线图跳过。总力指标和模型图照常生成。checkpoint 自动保存输出模式，评估按其恢复；旧 v6 缺省为 `true`，不允许跨模式加载。直接力模式没有逐株实测标签监督，逐株值是由总力训练得到的贡献分配。

`output.drag_parity_axis_mode` 控制训练结束后的预测—实测散点图：默认 `independent` 按每张图自己的实测与预测值取范围，避免 baseline（逐株阻力相加的对照预测）过大时压缩模型散点；`shared` 则让两张图共用范围。两种模式的图内 x、y 都保持同范围、等比例并显示 `y=x` 参考线，不裁剪数据。命令行 `--drag-parity-axis-mode shared` 可以覆盖 YAML，实际模式写入配置快照。独立范围下需结合坐标刻度与误差指标比较两图。

这里的“硬度”是实测弯曲刚度 `EI`，单位 N·m²。`E` 是杨氏模量，表示材料抵抗弹性变形的能力，单位 Pa；`I` 是截面二次矩，表示截面形状对弯曲的影响，单位 m⁴。EI 是两者的乘积，既不是无量纲的相对倍数，也不是直接填写 E。每株的 EI 来自 JSONL 的 `plants[].stiffness`。

## 流速与旋转角度共享系数实验

设置 `model.predict_coefficient: true` 和 `model.shared_coefficient: true` 可单独训练此工况。模型读取标准化流速和旋转角度的正弦、余弦，为每个样本预测一个正系数 `c`。同一模型中，只要流速和旋转角度相同，株数、位置、刚度的变化都不会改变该系数。第 i 株的预测阻力等于 `c × 第 i 株的传统单株阻力`，训练时将各株预测阻力相加，与实测总阻力比较。

批量运行时，默认组与 `modern` 组均包含 `sample__shared_coefficient` 和 `plant_count__shared_coefficient`，分别用于按样本随机划分与按株数分组的比较。已有批次可通过 `--output-dir` 指定新的输出目录保存本次结果。

## base.yaml 中的输入与网络参数

### Transformer 新组件

以下开关默认都是 `false`，可以独立开启，也可以组合使用。三个开关会写进 checkpoint，评估时会按保存的结构恢复。

| YAML 配置 | 开启后的行为 |
|---|---|
| `model.use_gated_attention` | 每株水草为每个注意力头生成一个 sigmoid 门值，缩放聚合后的内容消息和成对几何消息 |
| `model.use_quest` | 将 RoPE 旋转后的 Key 缩放为单位向量，保留 Query 的长度，用两者的点积打分 |
| `model.use_derf` | 用逐元素 Dynamic erf 替换 LayerNorm，保留由 `use_conditional_layernorm` 控制的 FiLM |

在仓库根目录生成或运行新组件的消融批次：

```powershell
# 生成各工况 YAML、公共划分及比较表，便于先检查计划。
python -m model.run_ablation --suite modern --dry-run

# 按原计划训练；再次执行时跳过已完整完成的工况。
python -m model.run_ablation --suite modern
```

`modern` 实验组沿用 `sample` 和 `plant_count` 两种划分。它先运行默认组的 26 个工况，再追加两种划分各七种新组件组合，共 40 个工况。三个新组件全关闭的原模型与原有工况重合，只运行一次。同一划分下所有算法和组件组合共享训练、验证和测试索引。

默认输出到仓库同级的 `ablation_291_modern`，可用 `--output-dir` 指定其他目录。此目录用于新的 40 工况计划；旧版 `model/plant_count` 计划保存在原目录中。默认五折交叉验证加一次全量重训，每个工况均生成各折与全量结果。

`artifacts` 中按指标生成 `comparison_MAPE_D.png`、`comparison_RMSE_D.png`、`comparison_MAE_D.png`、`comparison_sMAPE_D.png` 和 `comparison_R2.png`。每张图左侧是 sample，右侧是 plant_count，同一行对应同一配置。两侧共享刻度；R² 出现负值时使用统一的较低中轴基准，刻度和柱端都标注实际值。尚未完成或无定义的指标以空缺显示。

默认的 `legacy` 实验组继续使用原有矩阵。对已有历史批次可用 `--summarize-only` 重建比较表；用新代码重新训练时，请用 `--output-dir` 指定新批次目录，便于按代码版本保留结果。

### 传统基线与数据输入

`baselines` 节点定义 MLP、Ridge、SVR、Random Forest 的独立参数，批量入口
`python -m model.run_ablation` 会自动运行它们，不需要额外添加消融开关。每种分组方式
各运行一次 baseline，与五个 Transformer 工况共同读取同一份公共划分。输入为
37×6+1=223 列：每格点的有无标记、真实 x/y、角度 sin/cos、log(EI/EI_ref)，再加真实流速。
`EI_ref` 使用 `model.stiffness_reference_nm2`，不从验证或测试数据拟合。

MLP 的 `max_iter` 是训练迭代预算上限，同时受 `training.max_epochs` 限制；内部
`early_stopping` 必须为 false，避免 sklearn 再次随机划分验证集。目标标准化只用 train
统计，SVR 的 epsilon 因而是标准化后的容忍量，不是 N。`training.mirror_augmentation`
对所有算法一致生效，只增强 train。设置 `baselines.write_plots=false` 可省略 baseline
及批次的图片，预测 CSV、指标 JSON 和比较表照常保存。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `model.predict_coefficient` | `true` | 是否预测 c 系数；`false` 时直接预测 N 单位单株力并停用传统求解器 |
| `model.global_input_dim` | 3 | 全局输入 `[标准化 U, sin(A), cos(A)]` 的维数 |
| `model.global_hidden_dim` | 64 | 现有 `GlobalEncoder` 全连接网络的中间维数 |
| `model.plant_encoder_hidden_dim` | 128 | 逐株角度/EI 编码网络的中间维数 |
| `model.stiffness_reference_nm2` | 1.0 | `log(EI/EI_ref)` 中的参考 EI，单位 N·m²，必须正且有限 |
| `model.d_model` | 256 | 每株 Token 的维数，即代表该株的特征向量长度 |

单株角度 θ 先从 degree 转成 radian，再计算三角函数。逐株编码器的输入是：

```text
[sin(θ), cos(θ), log(EI / EI_ref)]
    → Linear(3,128) → SiLU → Linear(128,d_model)
```

`Linear` 是可学习的线性变换，`SiLU` 是非线性激活函数，组合起来构成 MLP，也就是一个小型全连接神经网络。以 `EI_ref=1.0 N·m²` 为例，EI 为 `0.5/1/2 N·m²` 时，第三项分别是 `log(0.5)`、`0`、`log(2)`；除以 EI_ref 后，log 的输入没有单位。

数据始终提供三个全局输入：流速 U（m/s）、共同转盘角 A 的正弦与余弦。只有 U 用训练集统计量标准化。模型内部的 `global_input_dim` 可选 3、5、7；选择 5 时补入二倍角的正弦余弦，选择 7 时再补入三倍角，两者都不引入额外观测量。默认 3 保持旧模型行为。

## 默认力与转盘角

本节及物理参数说明适用于 `predict_coefficient=true`。默认力是 `seagrass_drag` 根据叶片变形计算的理论参考阻力，单位 N；它不是实验标签。网络输出逐株修正系数，总阻力等于各株 `默认力 × 修正系数` 之和。实验标签仍为 JSONL 的 `measurements.FX_0`，训练使用原有的非负截断策略。

JSONL 的 angle 是转盘角 A。每株默认有相隔 120° 的三列叶片，传给求解器的相对来流角固定按以下顺序排列：

```text
第一列：(A + 60) % 360
第二列：(A + 180) % 360
第三列：(A + 300) % 360
```

例如 A=0° 对应 `[60,180,300]`，A=75° 对应 `[135,255,15]`。原程序的遮蔽处理与列序有关，不能重新排序，也不能按 120° 周期合并缓存。`total_force_n` 已包含三列叶片及一次圆柱力，直接使用该标量，不额外乘以 3 或每列片数，不重新投影 FX/FY。

## physical.yaml version 3

version 3 使用逐株 EI，`material.stiffness_unit: N*m^2` 声明其单位，删除统一的 `material.young_modulus_pa`。几何与流体参数对整次训练统一生效；EI 随植株变化。`geometry.cylinder_diameter_m` 保留当前实验的 `0.015 m`。

| 配置组 | 内容 | 单位与解释 |
|---|---|---|
| `geometry` | 圆柱直径与浸水长度、叶片长度与厚度与宽度/高度、每列片数 | 长度均为 m；`cylinder_height_m=0.17` 表示实测浸水长度，不是原记录0.23 m实体总高；`blade_height_m` 是单片 h，不是整株叶片区高度 |
| `material` | `stiffness_unit` | 固定为 `N*m^2`；每株实际 EI 在 JSONL 中填写 |
| `fluid` | `water_density_kg_m3` | 水密度，kg/m³；真实流速从每条 JSONL 读取 |
| `drag` | 叶片与圆柱阻力系数 | 无量纲，是物理受力公式的输入，不是网络输出的逐株系数 |
| `solver` | 节点数、迭代上限、位移容差和遮蔽参数 | 节点数至少 5；位移容差为 m；遮蔽比例表示保留力的比例 |

矩形叶片截面的计算与单位如下：

```text
I = h × t³ / 12          # h、t 的单位为 m，I 的单位为 m⁴
E = EI / I              # EI 为 N·m²，因此 E 为 N/m²，也就是 Pa
```

适配器用每株 EI 换算 E，交给原求解器；神经网络和物理默认力使用同一份 EI。不会把 stiffness 当作旧 E 的倍数，也不会为 EI=1 自动套用旧材料模量。正式训练应核对实际几何和实测 EI。

2026-11-17实测更新：圆柱受力使用浸水长度0.17 m；刚性baseline的相邻网格中心距为0.075 m、`grid_spacing_status=measured`。后者在 `base.yaml → baselines.rigid_cylinders` 配置，数据坐标仍保持单位格距，不改写JSONL。单片叶片宽度、叶片覆盖高度和叶片之间的间距不能按这两个测量值替换。

当前单株模型：叶片长 0.05 m、厚 0.002 m、宽 0.025 m，三列各 3 片（全株 9 片）。叶片参数以 `model/configs/physical.yaml` 为准；仅计算柱体阻力的基线不使用这些叶片参数。

`max_iterations: 3000` 保持原柔性模式；`0` 是原脚本的刚性参考分支，同时跳过柔性求解和遮蔽。软材料时，原程序可能将非零迭代上限提高到至少 3000，并将容差收紧到最多 1e-6 m。原 MATLAB 兼容接口的 H_soft/b 不影响默认力，不要求在 YAML 中填写。

不同角度、真实流速或 EI 分别求解；完全相同的物理参数和组合复用进程内缓存，EI 是缓存身份的一部分。求解未达到容差时，保留原程序的 `ConvergenceWarning` 告警与有限计算结果；非法参数或非有限结果会停止加载。默认力在 CPU 的数据加载阶段计算，不在每个训练 batch 中重复求解梁变形。

## 数据、镜像与 checkpoint 兼容边界

schema v3 要求每株显式填写正且有限的 `stiffness`；缺失、零、负数、NaN 和 Infinity 都会报错。v3 允许有限小数角度，并沿用连续旋转坐标校验。历史 v1/v2 可以兼容读取，在内存中补 `EI=1.0 N·m²`，原文件不改写。

当前 `datasets/` 递归全部 10 份 JSONL 和根目录 `dataset.jsonl` 已迁移为 v3，每株统一填 `1.0 N·m²`。`Experiment/output/dataset.jsonl` 与 `visualization/dataset_0.4.jsonl` 保留原字节。历史统一赋值用于明确格式，不能让网络学到跨 EI 规律，后续需要不同实测 EI 的训练数据。

训练镜像增强保留 EI，并重建镜像角的逐株特征与全局 sin/cos。系数模式还重新计算物理默认力，因为原求解器不保证 `F(A)=F(-A)`；直接力模式跳过该求解，保持零占位张量。验证集和测试集不进行镜像增强。

新模型使用 checkpoint 版本 6。checkpoint 是保存权重、输入结构、标准化统计和物理参数的模型状态文件；训练恢复与评估拒绝旧版本，需要重新训练。历史数据的 v1/v2 读取兼容不等于旧权重兼容。评估恢复 checkpoint 中的完整物理配置，不因磁盘上的 YAML 后续改动而改变已训练模型的含义。

## 单独核对一个工况

在项目根目录启动 Python 后执行以下示例。参数集中在示例开头；角度为转盘 degree，流速为 m/s，刚度为 N·m²。

```python
from model.hydro.physics import load_physical_config
from model.hydro.calculated_force import column_angles_for_turntable

# 这四个变量是需要修改的运行参数，物理几何和求解设置仍由 YAML 提供。
ANGLE_DEG = 75.0
FLOW_SPEED_M_S = 0.2
STIFFNESS_NM2 = 1.0
PHYSICAL_CONFIG_PATH = "model/configs/physical.yaml"

# load_physical_config 接收 YAML 路径，返回包含几何、单位和求解器参数的配置对象。
physical = load_physical_config(PHYSICAL_CONFIG_PATH)

# column_angles_for_turntable 接收转盘角，返回按固定列序排列的三个相对来流角。
print(column_angles_for_turntable(ANGLE_DEG))

# single_drag_for_angle 的 angle、flow_speed、stiffness 分别是转盘角、真实流速、EI。
# 返回值为该孤立单株的默认阻力 N；version 3 必须显式提供 stiffness。
print(physical.single_drag_for_angle(ANGLE_DEG, FLOW_SPEED_M_S, stiffness=STIFFNESS_NM2))
```

运行参数应保存在 YAML 或 JSONL 中，无需为了调整材料去修改物理适配器和原求解器。
