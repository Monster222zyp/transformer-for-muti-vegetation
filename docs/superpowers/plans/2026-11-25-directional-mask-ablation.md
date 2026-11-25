# Directional Attention Mask 消融实验脚本实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新增独立的批量消融脚本 `model/run_directional_mask_ablation.py` 及配套单元测试，在固定标准主模型核心开关全开的前提下，系统比较 `none`、`hard` 及 `soft`（`relu` / `squared_relu` / `log1p_relu`）共 5 组 mask 配置在 `sample` 与 `plant_count` 两种 5 折划分下的表现。

**Architecture:** 复用 `model/run_ablation.py` 已验证的文件锁、原子读写、哈希摘要和子进程训练工具（零修改 `run_ablation.py` 本身），在独立脚本中封装面向 mask 消融的 10 工况矩阵、参数校验、批次清单、Markdown/CSV 汇总表与双向对比图；通过独立的 `MANIFEST_KIND` 隔离批次目录所有权。

**Tech Stack:** Python 3.10+、`PyYAML`、`matplotlib`、`pytest`（运行环境：`C:\Users\Mayn\miniconda3\envs\Transformer\python.exe`）、仓库内 `model.run_ablation`、`model.models.attention`、`model.models.model`、`model.training.config`、`model.training.split_manifest`。

**Spec:** `docs/superpowers/specs/2026-11-25-directional-mask-ablation-design.md`

## Global Constraints

- 零修改 `model/run_ablation.py`、模型网络代码（`model/models/`）及已有消融输出目录。
- 复用 `model.models.attention` 的 `DIRECTIONAL_ATTENTION_MODES`、`DIRECTIONAL_SOFT_ACTIVATIONS`、`DEFAULT_DIRECTIONAL_SOFT_ACTIVATION`，不硬编码漂移。
- 固定模型配置（A 方案）：`use_rope=True`、`use_relative_value=True`、`predict_coefficient=True`、`use_conditional_layernorm=True`、`condition_value_on_global=True`、`condition_relative_value_on_global=True`、`shared_coefficient=False`、`use_gated_attention=False`、`use_quest=False`、`use_derf=False`。
- 默认批次输出目录：`../ablation_291_directional_mask`（相对仓库根目录 `REPO_ROOT.parent`）；独立 `MANIFEST_KIND = "hydrotransformer_directional_mask_ablation_v1"`。
- 编码风格遵循仓库惯例：中文注释与 docstring、默认参数集中在文件顶部、UTF-8 BOM CSV、原子写文件、单元测试模拟子进程且不触发真实训练。

## Review Focus

- `base.yaml` 中若手动改动或关闭核心开关/开启新组件，`case_config` 必须强制覆盖为 A 方案固定值，不能泄漏基准 YAML 的开关。
- `data.physics_config_path` 为 `null` 时必须在创建批次清单前报错退出，且不留下 `batch_manifest.json`。
- `--soft-strength` 收到负数、NaN 或无穷大时必须明确报错拒绝；非 `soft` 工况（`none`/`hard`）在 YAML 中保留合法的 `directional_soft_activation` 与 `directional_soft_strength` 供 `HydroTransformer` 校验，但在比较表与 CSV 中显示为空/`—`。
- 非空且不属于本脚本的目录（含 `run_ablation.py` 的旧批次目录）必须拒绝且不得修改其中任何文件。
- 子进程返回 0 但未完成全量重训（`final_retraining_performed=False`）、运行期间数据或代码被改动、或收到 `KeyboardInterrupt` 时，分别标记 `failed`、拒绝混跑或标记 `interrupted`；`--summarize-only` 仍可只读汇总历史结果。

---

### Task 1: 实验矩阵、配置生成与批次准备内核

**Files:**
- Create: `model/run_directional_mask_ablation.py`
- Test: `model/tests/test_directional_mask_ablation.py`

**Interfaces:**
- Consumes: `model.models.attention.{DEFAULT_DIRECTIONAL_SOFT_ACTIVATION, DIRECTIONAL_ATTENTION_MODES, DIRECTIONAL_SOFT_ACTIVATIONS}`、`model.models.model.MODERN_COMPONENT_DEFAULTS`、`model.training.config.load_config`、`model.training.split_manifest.make_split_manifest`、`model.run_ablation.{ARTIFACTS_NAME, CONFIG_NAME, DEFAULT_CONFIG_PATH, DEFAULT_PYTHON, LOG_NAME, MANIFEST_NAME, REPO_ROOT, SHARED_SPLITS_NAME, SPLIT_MODES, STATE_NAME, TRANSFORMER_ESTIMATOR, batch_lock, execute_training, fingerprint, read_json, sha256, timestamp, write_json}`
- Produces:
  - 常量：`DEFAULT_OUTPUT_ROOT`、`MANIFEST_KIND`、`MASK_VARIANTS`、`FIXED_MODEL_SWITCHES`、`MASK_LABELS`
  - `case_specs() -> list[dict[str, Any]]`
  - `validate_output_root(root: Path) -> None`
  - `build_plan(arguments: argparse.Namespace) -> dict[str, Any]`
  - `case_config(plan: dict[str, Any], spec: dict[str, Any], root: Path) -> dict[str, Any]`
  - `prepare_batch(root: Path, plan: dict[str, Any]) -> dict[str, Any]`
  - `completed_metrics(root: Path, plan: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]`
  - `training_command(python: Path, root: Path, spec: dict[str, Any]) -> list[str]`

- [ ] **Step 1: 编写 Task 1 的失败测试**

在 `model/tests/test_directional_mask_ablation.py` 中编写轻量 fixture（`_arguments`、`_simulate_training`）与以下测试，覆盖 10 工况矩阵、固定开关强制覆盖、共享划分、`--soft-strength` 非法值拦截、`physics_config_path=None` 拒绝、非自有目录保护（含伪造旧 `run_ablation.py` manifest）：

```python
def test_case_specs_and_case_configs_enforce_fixed_switches_and_mask_matrix(tmp_path: Path) -> None:
    # 故意把 base.yaml 的核心开关改乱、modern 全开，验证 case_config 强制恢复 A 方案
    # 验证生成 10 个工况（sample/plant_count × none/hard/soft_relu/soft_squared_relu/soft_log1p_relu）
    # 验证去掉 mask 字段、split_mode、artifact_dir 后，10 份配置逐项完全一致
    # 验证 none/hard 的 YAML 仍保留合法 directional_soft_activation 与 directional_soft_strength
    # 验证训练命令均调用 model.train 且带 --mode cv --config --artifact-dir

def test_soft_strength_override_and_validation(tmp_path: Path) -> None:
    # 验证 --soft-strength 2.5 写入所有 soft 工况配置与 plan
    # 验证 --soft-strength -0.1 / nan / inf 抛出 ValueError 且不创建 manifest

def test_null_physics_config_path_is_rejected(tmp_path: Path) -> None:
    # 验证 physics_config_path=None 抛出 ValueError，不创建 manifest

def test_unowned_or_legacy_ablation_directory_is_rejected(tmp_path: Path) -> None:
    # 验证非空普通目录、以及含 run_ablation.py 的 MANIFEST_KIND 的目录均被 validate_output_root 拒绝且原文件不被改动
```

- [ ] **Step 2: 运行测试确认失败（RED）**

Run: `C:\Users\Mayn\miniconda3\envs\Transformer\python.exe -m pytest model/tests/test_directional_mask_ablation.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'model.run_directional_mask_ablation'`）

- [ ] **Step 3: 实现 Task 1 所需函数与常量**

在 `model/run_directional_mask_ablation.py` 实现：
- 顶部集中定义默认值与常量：`DEFAULT_OUTPUT_ROOT = REPO_ROOT.parent / "ablation_291_directional_mask"`、`MANIFEST_KIND = "hydrotransformer_directional_mask_ablation_v1"`、`MASK_VARIANTS`（顺序为 `none`、`hard`、`soft+relu`、`soft+squared_relu`、`soft+log1p_relu`，并用断言或校验保证全部取自 `DIRECTIONAL_ATTENTION_MODES` / `DIRECTIONAL_SOFT_ACTIVATIONS`）、`FIXED_MODEL_SWITCHES`（A 方案 10 个布尔开关）。
- `case_specs() -> list[dict[str, Any]]`：返回 `2 × 5 = 10` 个工况字典，字段包含 `case_id`（`{split}__mask_{variant}`）、`split_mode`、`estimator`（`"transformer"`）、`directional_attention_mode`、`directional_soft_activation`（仅 `soft` 为对应函数名，其余为 `None`）。
- `validate_output_root(root: Path) -> None`：拒绝仓库根或其祖先、符号链接、或非空且 `batch_manifest.json` 的 `kind != MANIFEST_KIND` 的目录。
- `build_plan(arguments: argparse.Namespace) -> dict[str, Any]`：
  - 校验 `physics_config_path` 非 `None`；
  - 校验 `--soft-strength`（若传入则必须为有限非负数且非 bool，覆盖 `config["model"]["directional_soft_strength"]`；否则校验 YAML 中的值同样为有限非负数）；
  - 使用 `make_split_manifest` 生成 `sample` 与 `plant_count` 公共划分；
  - 对 `arguments.config`、`dataset`、`physics_config_path`、本脚本自身、`model/run_ablation.py`、`model/train.py` 及 `model/{models,training,hydro}/**/*.py` 计算 `input_sha256`；
  - 返回带 `kind`、`fingerprint`、`cases`、`shared_splits` 的 plan 字典。
- `case_config(plan, spec, root) -> dict[str, Any]`：强制覆盖 `FIXED_MODEL_SWITCHES`、写入 `directional_attention_mode`，`soft` 工况写入对应 `directional_soft_activation`，非 `soft` 工况统一写入 `DEFAULT_DIRECTIONAL_SOFT_ACTIVATION` 以保证 YAML 合法且规范化；设置 `split_mode`、`split_manifest_path`、`split_manifest_fingerprint`、`artifact_dir`、`estimator="transformer"`。
- `prepare_batch(root, plan) -> dict[str, Any]`、`completed_metrics(root, plan, spec) -> dict[str, Any]`、`training_command(python, root, spec) -> list[str]`。

- [ ] **Step 4: 运行 Task 1 测试确认全部通过（GREEN）**

Run: `C:\Users\Mayn\miniconda3\envs\Transformer\python.exe -m pytest model/tests/test_directional_mask_ablation.py -v`
Expected: 全部 PASS。

---

### Task 2: 汇总表、双向对比图、执行调度与完整 CLI 集成

**Files:**
- Modify: `model/run_directional_mask_ablation.py`
- Modify: `model/tests/test_directional_mask_ablation.py`

**Interfaces:**
- Consumes: Task 1 全部接口，以及 `model.run_ablation.{COMPARISON_BAR_HEIGHT, COMPARISON_COLORS, COMPARISON_DPI, COMPARISON_FIGURE_SIZE, COMPARISON_FONT_FAMILIES, COMPARISON_LABEL_OFFSET, COMPARISON_METRICS, COMPARISON_NEGATIVE_MARGIN, COMPARISON_ROW_HEIGHT, COMPARISON_SIDE_PADDING, COMPARISON_TICKS_PER_SIDE, COMPARISON_TITLE_PADDING, COMPARISON_VALUE_FONT_SIZE, COMPARISON_VALUE_OFFSET_POINTS, COMPARISON_VERTICAL_PADDING, ELAPSED_DECIMALS, finite_metric}`
- Produces:
  - `CSV_COLUMNS: tuple[str, ...]`
  - `comparison_case_label(row: dict[str, Any]) -> str`
  - `write_comparison(root: Path, plan: dict[str, Any]) -> list[dict[str, Any]]`
  - `write_comparison_plots(root: Path, rows: list[dict[str, Any]]) -> None`
  - `run_cases(root: Path, plan: dict[str, Any], arguments: argparse.Namespace) -> int`
  - `build_parser() -> argparse.ArgumentParser`
  - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: 编写 Task 2 的失败测试**

在 `model/tests/test_directional_mask_ablation.py` 中追加测试：

```python
def test_dry_run_full_run_resume_and_comparison_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. --dry-run 返回 0，生成 10 份 config.yaml、shared_splits.json、comparison.csv（全 prepared）且不建 artifacts
    # 2. 替换 execute_training 为模拟训练器运行 main()，返回 0；10 行均为 completed
    # 3. 校验 comparison.csv 与 comparison.md：
    #    - none/hard 行的 directional_soft_activation 与 directional_soft_strength 为空 / "—"
    #    - soft 行的函数与强度如实记录
    #    - sample 和 plant_count 各自独立标出 best_MAPE_D_in_split 与 best_R2_in_split
    #    - 保留合法负 R²、artifacts/comparison.csv 与根目录逐字节一致
    # 4. 再次运行 main() 跳过所有已完成工况（不调用 execute_training）；--summarize-only 返回 0

def test_comparison_plots_align_splits_and_preserve_negative_r2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 验证 5 张对比图生成到 artifacts/comparison_<metric>.png
    # 验证 sample 在左（负宽）plant_count 在右（正宽）、负 R² 正确标注、缺失侧显示 "—"、纵轴为 5 个中文 mask 标签

def test_failure_continues_partial_cv_fails_changed_data_rejected_and_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. 首个工况非零退出不阻断其余 9 个；续跑仅重试失败的 1 个工况
    # 2. 零退出但 final_retraining_performed=False 时配合 --fail-fast 标为 failed 并中止
    # 3. 篡改 dataset.jsonl 后 --dry-run 返回 1，但 --summarize-only 仍返回 0
    # 4. KeyboardInterrupt 标为 interrupted、exit_code=130 并返回 130
```

- [ ] **Step 2: 运行测试确认新增测试失败（RED）**

Run: `C:\Users\Mayn\miniconda3\envs\Transformer\python.exe -m pytest model/tests/test_directional_mask_ablation.py -v`
Expected: FAIL（`AttributeError: module 'model.run_directional_mask_ablation' has no attribute 'main'` 等）

- [ ] **Step 3: 实现汇总表、双向对比图、调度与 CLI**

在 `model/run_directional_mask_ablation.py` 中实现：
- `CSV_COLUMNS`：包含 `case_id`、`split_mode`、`directional_attention_mode`、`directional_soft_activation`、`directional_soft_strength`、`status`、`MAPE_D`、`R2`、`MAPE_coverage`、`MAE_D`、`RMSE_D`、`sMAPE_D`、`best_MAPE_D_in_split`、`best_R2_in_split`、`fold_count`、`elapsed_seconds`、`exit_code`、`artifacts_dir`、`log_path`、`error`。
- `comparison_case_label(row)`：返回清晰中文标签，例如 `无屏蔽（none）`、`硬屏蔽（hard）`、`软惩罚（soft · relu）`、`软惩罚（soft · squared_relu）`、`软惩罚（soft · log1p_relu）`。
- `write_comparison(root, plan)`：原子写 `comparison.csv`、`comparison.md` 并镜像至 `artifacts/`（相对链接调整为 `../`）；非 `soft` 行中 `directional_soft_activation` 和 `directional_soft_strength` 在 CSV 为空、在 Markdown 为 `—`；按 `split_mode` 独立标记最优 `MAPE_D`（最小）和 `R2`（最大）。
- `write_comparison_plots(root, rows)`：按 `(directional_attention_mode, directional_soft_activation)` 对齐 `sample`（左）与 `plant_count`（右），输出 5 张 PNG 到 `root/artifacts/comparison_<metric>.png`，保留负 `R²` 公共基准与缺失占位 `—`。
- `run_cases(root, plan, arguments)`：顺序执行、跳过已完成、校验 `shared_splits` 与 `input_sha256`、捕获 `KeyboardInterrupt`（记录 `interrupted` / `130`）及运行错误、支持 `--fail-fast` 和 `--rerun-completed`。
- `build_parser()` 与 `main(argv=None)`：支持 `--config`、`--output-dir`、`--python`、`--data`、`--device`、`--max-epochs`、`--batch-size`、`--seed`、`--n-splits`、`--soft-strength`、`--dry-run`、`--summarize-only`、`--fail-fast`、`--quiet`、`--rerun-completed`，并加上 `if __name__ == "__main__": raise SystemExit(main())`。

- [ ] **Step 4: 验证新测试、真实 `--dry-run` 及全仓测试集（GREEN）**

Run:
1. `C:\Users\Mayn\miniconda3\envs\Transformer\python.exe -m pytest model/tests/test_directional_mask_ablation.py model/tests/test_ablation_runner.py -v`
2. 完整仓库测试：`C:\Users\Mayn\miniconda3\envs\Transformer\python.exe -m pytest`
3. 使用临时目录执行一次真实 `python -m model.run_directional_mask_ablation --dry-run --output-dir <tmp>`（并清理临时目录），确认真实 `base.yaml` + `dataset.jsonl` 生成的 `shared_splits.json` 与 `ablation_291/shared_splits.json` 完全一致，且 `git status` 显示未触碰 `model/run_ablation.py`。

Expected: 所有测试通过，真实 `--dry-run` 成功且 `shared_splits.json` 一致。
