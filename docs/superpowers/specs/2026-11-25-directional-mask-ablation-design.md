# Directional Attention Mask 消融实验脚本设计

## 目标与背景
- **意图**：系统评估 HydroTransformer 中 Directional Attention Mask 不同策略（关闭 `none`、硬屏蔽 `hard`、以及 `soft` 搭配三种惩罚函数 `relu` / `squared_relu` / `log1p_relu`）对多水草阻力预测精度的影响。
- **目标**：提供独立、可复现、支持断点续跑和自动汇总作图的批量消融脚本，在 `sample` 和 `plant_count` 两种 5 折交叉验证划分下对比 5 组 mask 配置（共 10 个工况），生成统一的 `comparison.csv`、`comparison.md` 和双向指标对比图。
- **非目标**：不修改任何模型结构或 `attention.py` 中的惩罚函数实现；不新增新的 soft 惩罚函数；不修改现有 `model/run_ablation.py` 及已有消融目录产物。
- **反目标**：不得因改动 `run_ablation.py` 破坏已有批次的 SHA-256 续跑校验；不得让不同工况使用不一致的数据划分；不得在未完成全量重训或配置不匹配时误标为 `completed`。

## 约束
- 沿用仓库既有架构与代码规范（中文注释与 docstring、默认参数集中在文件顶部、原子文件写入、文件锁、单测仅模拟子进程不触发真实训练）。
- 与 `model/configs/base.yaml` 的默认数据集、随机种子和 `make_split_manifest` 保持一致，从而在默认参数下得到与 `ablation_291` 完全相同的 5 折划分。
- 复用 `model/models/attention.py` 中已定义的合法集合 `DIRECTIONAL_ATTENTION_MODES` 和 `DIRECTIONAL_SOFT_ACTIVATIONS`，避免硬编码漂移。

## 方案对比与选择
1. **方案 1（已选定）：新建独立脚本 `model/run_directional_mask_ablation.py`**
   - 复用 `model/run_ablation.py` 的底层工具函数（文件锁、原子 JSON 读写、SHA-256、fingerprint、子进程训练执行、指标过滤等），不改动 `run_ablation.py` 本身。
   - **取舍**：仓库新增一个独立脚本及对应测试文件，但对原有 `legacy`/`modern` 消融完全零侵入，且报表列与图例专门面向 mask 消融，清晰无冗余列。
2. **方案 2（未采用）：在 `model/run_ablation.py` 中新增 `--suite directional_mask`**
   - 统一入口，但会改变 `run_ablation.py` 自身哈希导致旧批次续跑受阻，同时需要在原有 14 列比较表中塞入 mask 列或增加分支复杂度。

## 已确认的设计细节
- **固定模型配置（A 方案：标准主模型核心模块全开）**：
  - `use_rope: true`、`use_relative_value: true`、`predict_coefficient: true`
  - `use_conditional_layernorm: true`、`condition_value_on_global: true`、`condition_relative_value_on_global: true`
  - `shared_coefficient: false`、`use_gated_attention: false`、`use_quest: false`、`use_derf: false`
  - `directional_soft_strength`（默认沿用 `base.yaml` 的 `1.0`，同时提供 `--soft-strength` 可选覆盖）与 `directional_tolerance`（沿用 `base.yaml` 的 `1.0e-6`）
- **实验矩阵（2 种划分 × 5 种 mask 配置 = 10 工况）**：
  - 划分：`sample`、`plant_count`
  - Mask 配置：
    1. `mask_none`：`directional_attention_mode="none"`
    2. `mask_hard`：`directional_attention_mode="hard"`
    3. `mask_soft_relu`：`directional_attention_mode="soft"`, `directional_soft_activation="relu"`
    4. `mask_soft_squared_relu`：`directional_attention_mode="soft"`, `directional_soft_activation="squared_relu"`
    5. `mask_soft_log1p_relu`：`directional_attention_mode="soft"`, `directional_soft_activation="log1p_relu"`
- **入口与默认输出**：
  - 命令：`python -m model.run_directional_mask_ablation`
  - 默认批次目录：`../ablation_291_directional_mask`（可用 `--output-dir` 覆盖）
  - CLI 参数与 `run_ablation.py` 对齐：`--config`、`--output-dir`、`--python`、`--data`、`--device`、`--max-epochs`、`--batch-size`、`--seed`、`--n-splits`、`--soft-strength`、`--dry-run`、`--summarize-only`、`--fail-fast`、`--quiet`、`--rerun-completed`。
- **批次产物与可视化**：
  - `batch_manifest.json`（独立 `kind: "hydrotransformer_directional_mask_ablation_v1"`）、`shared_splits.json`、各工况独立 `config.yaml` / `run_state.json` / `training.log` / `artifacts/`。
  - `comparison.csv` 与 `comparison.md`（同步镜像至 `artifacts/`），明确列示 `split_mode`、`directional_attention_mode`、`directional_soft_activation`、`directional_soft_strength`、`status`、`MAPE_D`、`RMSE_D`、`MAE_D`、`sMAPE_D`、`R2` 等，按划分分别加粗最优 `MAPE_D` 和 `R2`。
  - 双向柱状对比图（左 `sample`，右 `plant_count`，覆盖 `MAPE_D`、`RMSE_D`、`MAE_D`、`sMAPE_D`、`R2`），输出至 `artifacts/comparison_<metric>.png`。

## 留给实现的事项
- 编写 `model/run_directional_mask_ablation.py`，尽量直接复用 `model/run_ablation.py` 与 `model/training/` 的公共函数。
- 编写 `model/tests/test_directional_mask_ablation.py`，使用临时目录和模拟训练器验证：10 工况配置与固定开关、共享划分一致性、干跑、汇总表与最优标记、失败隔离与续跑、配置/代码改动拒绝混跑、对比图生成，以及确认不触碰 `run_ablation.py`。
