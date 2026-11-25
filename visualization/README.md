# visualization 目录说明

本目录存放模型解释性绘图、预测切图和临时 JSONL 筛选工具。它不负责训练，也不定义正式实验数据。

## 当前文件

| 文件或目录 | 用途 |
|---|---|
| `plot_plant_coefficients.py` | 从 checkpoint 和 JSONL 生成逐株点图与 Gaussian 影响图 |
| `config.yaml` | 上述脚本的 checkpoint（训练后的模型文件）、数据、输出及绘图配置，路径相对于配置文件所在目录 |
| `plot_split_drag_comparison.py` | 把 prediction CSV 排序后按比例切成多张图 |
| `plot_drag_with_uncertainty.py` | 匹配双轮实验，绘制实验均值 ±1 个样本 SD 的高分辨率阻力对比图 |
| `plot_signed_drag_error.py` | 核对工况编号、实测阻力及测试折，绘制五种方法的有符号相对误差分布 |
| `plot_nonzero_distribution.py` | 统计构型中非零格点数；当前路径硬编码且导入即执行 |
| `filter_speed_04.py` | 原地保留 JSONL 中 0.4 m/s 样本 |
| `remove_speed_01.py` | 原地删除 JSONL 中 0.1 m/s 样本 |
| `dataset_0.4.jsonl` | 历史绘图子集，84 条 0.4 m/s 工况 |
| `summarized_data_0.4.csv` | 对应的历史条件表，字段与正式汇总略有不同 |
| `output/`、`output.zip` | 历史逐株图及其压缩归档 |

## 逐株 coefficient 或预测力绘图

默认配置使用 `datasets/towing_291/dataset.jsonl` 和本仓库同级 `ablation_291/sample__rope_on__relative_value_on/artifacts/final_model.pt`。请在完成该批次的完整 Transformer 训练后，从仓库根目录运行以下命令。图片写入该模型的 `artifacts/plant_figures/`。

```powershell
python visualization/plot_plant_coefficients.py `
  --config visualization/config.yaml
```

每个样本输出：

- `*_point_coefficients.png`：每个实际水草位置上的离散 `latent_coefficient`；
- `*_gaussian_influence.png`：把离散值用 Gaussian 核扩散成连续影响图，方便观察空间模式。

Gaussian 图是视觉插值，不代表水槽中被直接测量的连续力场。`latent_coefficient` 也不是实测逐株阻力。

当 checkpoint 的 `model.predict_coefficient=false` 时，脚本自动切换为逐株预测力：点图名为 `*_point_forces.png`，点图和 Gaussian 图的色条使用 N 单位；不读取物理配置，不调用传统求解器。开关来自模型 checkpoint，无需在绘图配置重复填写。直接力模式仍只有总力监督，逐株值是模型分配的贡献。总力 CSV 的切图和实验误差棒脚本也会识别 `predict_coefficient` 字段，省略无效的传统基线。

脚本按当前模型接口传入逐株角度 `plant_angles` 和实测弯曲刚度 `plant_stiffness`（EI，单位 N·m²），并与模型使用相同的 CPU/CUDA 设备。两项属性来自 JSONL 中的逐株记录，不需要重新训练模型。

出现低 EI 的 `NumericalStabilityWarning` 时，表示物理求解器提示可能数值不稳定；它本身会继续求解，与“新模型需要 plant_angles 和 plant_stiffness”的输入缺失异常不同。应核对 EI 的实测值和单位，不能通过改大 EI 来修复输入接口问题。

脚本会清空配置的输出目录后重建图片。不要把输出指向仓库根、训练产物目录或混有其他文件的目录。

## 预测对比切图

### 两轮实验的误差棒

`plot_drag_with_uncertainty.py` 读取合并各折测试集的预测 CSV 和重复性 CSV，按
`model_id + angle + flow_speed` 匹配工况。两轮实验均值是蓝色曲线的中心值，
误差棒为样本标准差 SD，采用 `ddof=1`。两次测量时 `SD=abs(F1-F2)/sqrt(2)`。
脚本检查预测是否覆盖重复性表中全部 60° 整数倍、两轮完整且 `retained=True` 的工况，并逐条检查 `sample_id` 和两轮均值。当前 `towing_291` 有 291 个合格工况。

```powershell
python visualization/plot_drag_with_uncertainty.py
```

默认读取同级 `ablation_291/sample__rope_on__relative_value_on/artifacts/cv_predictions.csv`
和本仓库的 `datasets/towing_291/repeatability.csv`。预测表由当前批次训练产生。
使用 `--predictions` 和 `--repeats` 可指定同一历史批次的两份输入，使用 `--output-stem` 可选择归档目录以外的新输出位置。默认在预测表旁保存以下文件。

- `cv_drag_comparison_with_uncertainty.png`：10800×3600 像素，600 dpi。
- `cv_drag_comparison_with_uncertainty.svg`：可放大查看的矢量图。
- `cv_drag_comparison_with_uncertainty_detail.png/.svg`：保留全部样本，仅显示实验与预测的细节版，方便看清 SD。
- `cv_drag_comparison_with_uncertainty_data.csv`：按绘图横坐标排序的预测、实验均值和 SD。

点大小默认为 0.45 pt，并取消点边框；连线为 0.50 pt，深色误差棒为 0.90 pt。
原图的点大小为 2.5 pt；排序仍为 `isolated_drag`、`target_drag`、
`source_index` 升序。路径、点大小、线宽、分辨率和尺寸可用 CLI 覆盖，详见 `--help`。
默认拒绝覆盖已有输出，重画可加 `--overwrite`。预览和输入、输出摘要写入图旁的
`cv_drag_comparison_with_uncertainty_audit/`，可用 `--audit-dir` 指定其他位置。

### 五种方法的有符号相对误差

有符号相对误差等于（预测阻力 − 实测阻力）/ 实测阻力 × 100%，正值表示高估。完成按样本划分的完整 Transformer 及三种圆柱模型后，从仓库根目录运行下列命令。第五种方法使用 Transformer 预测表中的单株力直接求和值。

```powershell
python visualization/plot_signed_drag_error.py
```

脚本默认从 `../ablation_291` 读取各方法的跨折测试预测，按 `datasets/towing_291/dataset.jsonl` 核对全部工况的编号和实测阻力，图片写入同一消融目录的 `artifacts/`。使用 `--batch` 和 `--dataset` 可显式选择其他批次及其数据。复核历史结果时，可用 `--output-dir` 将图片写到归档目录外。

### 按样本比例切图

默认输入是 `../ablation_291/sample__rope_on__relative_value_on/artifacts/fold_0/test_predictions.csv`。也可以显式选择其他预测文件，例如在仓库根目录运行以下命令。

```powershell
py -3.11 visualization/plot_split_drag_comparison.py `
  ../ablation_291/sample__rope_on__relative_value_on/artifacts/fold_0/test_predictions.csv `
  --cuts 0.3 0.6 `
  --output-dir visualization/test_parts `
  --title "Fold 0 test"
```

输入至少需要 `isolated_drag,target_drag,predicted_drag` 三列。切图只是改变展示范围，不改变预测数据。

## JSONL 速度筛选

两个工具都会原地替换输入，默认目标 `visualization/dataset.jsonl` 当前不存在。安全用法是先复制：

```powershell
Copy-Item Experiment/output/dataset.jsonl visualization/dataset_0.4.jsonl
py -3.11 visualization/filter_speed_04.py visualization/dataset_0.4.jsonl
```

或：

```powershell
Copy-Item Experiment/output/dataset.jsonl path/to/working_copy.jsonl
py -3.11 visualization/remove_speed_01.py path/to/working_copy.jsonl
```

不要对唯一完整数据运行筛选器。筛选结果应在文件名或 manifest 中写明规则和源数据版本。

## 相关文档

- [数据字典与文件物理意义](../文档/维护者指南/数据字典与文件物理意义.md)
- [脚本与端到端工作流](../文档/维护者指南/脚本与端到端工作流.md)
- [训练产物与结果解释](../文档/维护者指南/训练产物与结果解释.md)
- [维护规范与已知问题](../文档/维护者指南/维护规范与已知问题.md)

