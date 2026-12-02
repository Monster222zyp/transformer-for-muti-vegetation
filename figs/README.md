# 论文图归档

每个子文件夹的名称与论文图片的文件名对应，省略扩展名。论文仍从 `article/asserts` 读取现用图片。以下命令在项目根目录运行。

| 子文件夹 | 内容 |
| --- | --- |
| `mainfig` | 同版 PDF、内嵌素材的 SVG、与 `assets/` 一起使用的外链 SVG、生成脚本和浏览器换图工具。 |
| `model_architecture` | 同版 PDF、文字可编辑的 SVG、将文字转成图形曲线的 SVG、生成脚本和脚本依赖的 `generate_figures.py`。 |
| `fig2_geometry` | 论文引用的同版 PDF。尚未找到该版本的生成脚本。 |
| `fig_configurations` | 同版 PDF、从 Git 恢复的同版 SVG、绘图脚本和已验证的输入文件。 |
| `physical_baseline` | 现用 PNG 和可导出 SVG 的绘图脚本。现有实验批次生成的样本统计与现用图不同，尚缺同版实验输入和同版矢量文件。 |
| `results_metrics_horizontal` | 同版 PDF、绘图脚本和已验证的指标表 `comparison.csv`。 |
| `single_plant` | 论文现用 JPG 原图。 |

## 生成命令

主图脚本从同目录的 `assets/` 读取素材，在脚本所在目录生成 SVG 和换图工具。重新运行会覆盖该目录中的对应文件。

```powershell
python figs/mainfig/generate_overview_v2.py
```

模型架构图脚本依赖 Matplotlib、PyMuPDF、Pillow 和 Windows 字体。用 `--output` 指定输出位置。

```powershell
python figs/model_architecture/generate_spatial_architecture.py --output figs/model_architecture/generated
```

实验配置图和五指标总览图已用归档的输入文件在临时目录生成。生成的 PDF 与论文版本用同一工具渲染后逐像素一致。以下命令将输出放入各自的 `generated` 子目录。

```powershell
python figs/fig_configurations/plot_configurations.py --input figs/fig_configurations/layout_input.csv --stiffness figs/fig_configurations/stiffness_config.yaml --output-stem figs/fig_configurations/generated/fig_configurations
python figs/results_metrics_horizontal/plot_ablation_dumbbells.py --csv figs/results_metrics_horizontal/comparison.csv --output-dir figs/results_metrics_horizontal/generated
```

物理基线脚本需要匹配的实验批次和数据集。找到原始输入后，可通过 `--batch`、`--dataset` 和 `--output-dir` 指定它们。运行 `python figs/physical_baseline/plot_signed_drag_error.py --help` 查看参数。











## 注意：这个文件夹里保存所有的图片的矢量形式，用于留档以方便后续修改。请严格按照**一张图一个子文件夹**的形式储存