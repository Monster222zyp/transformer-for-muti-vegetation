# 论文图归档

每个子文件夹的名称与论文图片的文件名对应，省略扩展名。论文仍从 `article/asserts` 读取现用图片。以下命令在项目根目录运行。

| 子文件夹 | 内容 |
| --- | --- |
| `mainfig` | 同版 PDF、内嵌素材的 SVG、与 `assets/` 一起使用的外链 SVG、生成脚本和浏览器换图工具。 |
| `model_architecture` | 同版 PDF、文字可编辑的 SVG、将文字转成图形曲线的 SVG、生成脚本和脚本依赖的 `generate_figures.py`。 |
| `fig2_geometry` | 论文引用的 PDF、预览 PNG 和生成脚本 `make_fig2_geometry.py`。 |
| `fig_configurations` | 同版 PDF、SVG、PNG、绘图脚本和已验证的输入文件。 |
| `physical_baseline_parity_trend` | 论文现用图（正文对比图）：同版 PDF、PNG 和生成脚本。脚本读取 `physics_discussion_analysis/tables` 与 `ablation_291`、`ablation_final` 的预测结果，路径相对项目根目录。 |
| `fig_measured_speed_exponent_lines` | 论文现用图：同版 PDF、PNG 和生成脚本（读取 `p2_exponents_per_layout_angle.csv`）。 |
| `fig_measured_scale` | 论文现用图的 PDF、PNG 和生成脚本 `make_fig_measured_scale.py`（读取 `p1_condition_frame.csv`）。 |
| `single_plant` | 论文图 2(c) 的单株参数标注图，归档矢量标注 PDF 和 300 PPI PNG。 |

## 生成命令

主图脚本从同目录的 `assets/` 读取素材，在脚本所在目录生成 SVG 和换图工具。重新运行会覆盖该目录中的对应文件。

```powershell
python figs/mainfig/generate_overview_v2.py
```

模型架构图脚本依赖 Matplotlib、PyMuPDF、Pillow 和 Windows 字体。用 `--output` 指定输出位置。

```powershell
python figs/model_architecture/generate_spatial_architecture.py --output figs/model_architecture/generated
```

植株几何示意图使用 Matplotlib，在脚本所在目录生成 PDF 和 PNG。将 PDF 同步到中文版论文的图片目录。

```powershell
python figs/fig2_geometry/make_fig2_geometry.py
Copy-Item figs/fig2_geometry/fig2_geometry.pdf article/asserts/fig2_geometry.pdf
```

实验配置图使用同目录下的布局 CSV 和刚度 YAML，生成 PDF、SVG 和 PNG。

```powershell
python figs/fig_configurations/plot_configurations.py --input figs/fig_configurations/layout_input.csv --stiffness figs/fig_configurations/stiffness_config.yaml --output-stem figs/fig_configurations/fig_configurations
```

实测群体干扰因子图和速度指数图读取仓库旁的 `physics_discussion_analysis/tables` 中的 CSV，使用 Windows 微软雅黑字体，在各自的脚本目录生成 PDF 和 PNG。

```powershell
python figs/fig_measured_scale/make_fig_measured_scale.py
python figs/fig_measured_speed_exponent_lines/make_fig_speed_exponent.py
```











## 注意：这个文件夹里保存所有的图片的矢量形式或者生成脚本，用于留档以方便后续修改。请严格按照**一张图一个子文件夹**的形式储存
