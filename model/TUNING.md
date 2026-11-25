# 持续超参数搜索

`model/tune.py` 是独立调参入口，复用现有数据加载、Transformer 和单折训练函数。
它不调用正式 CV 的最终全量重训，不改写 `base.yaml`，不清理正式训练产物。

## 安装和启动

在已经能训练本项目的 Python 环境中安装额外依赖，然后在项目根目录运行：

```powershell
python -m pip install -r model/requirements-tune.txt
python -m model.tune
```

默认持续运行，直到按 `Ctrl+C`。下次执行完全相同的命令会自动恢复，无须指定 `--resume`。
不要同时用两个终端操作同一个输出目录；脚本会用文件锁阻止并发写入。

旧版单种子目录会保留原样，不能直接成为新版多种子搜索的数据库。首次运行新版时，
如默认目录已经有旧记录，请指定新目录：

```powershell
python -m model.tune --output-dir output/hyperparameter_search_multiseed
```

单独更新旧目录的帕累托报告，不启动训练、不改变原试验状态和分数：

```powershell
python -m model.tune --refresh-pareto
```

默认每折最多训练 150 个 epoch，验证 loss 连续 30 轮没有改善则提前停止。
`epoch` 表示完整遍历训练集一轮。每种协议的折数继承 `base.yaml`，当前为 5。
如需从第一次运行起就用正式预算：

```powershell
python -m model.tune --max-epochs 500 --patience 100
```

已有目录的预算必须保持一致；换预算、数据、模型训练代码或划分时，使用新目录。扩大已有参数范围可以在原目录继续。
模型采用的 cosine 学习率计划依赖最大 epoch，短预算得到的排名可能与长预算不同。

## 优化目标和评估口径

每个参数组合分别运行 `sample` 和 `plant_count` 两种交叉验证：

- `sample` 按样本划分。
- `plant_count` 将水草根数相同的样本作为不可拆分的组；测试的是未见根数的泛化。

默认分数沿用项目正式 CV 的 `aggregate.MAPE_D` 口径：先合并各折外层留出集
（代码称为 `test`）的预测，再计算逐有效样本的 MAPE，不是各折 MAPE 的简单平均。
每个种子的分数为 `(sample.MAPE_D + plant_count.MAPE_D) / 2`，越小越好。
同一套超参数尝试全部指定训练种子后，选平均分数最低的那个种子，将其两项指标
一起作为这套参数的完整结果。Optuna 仍使用这个单一数值搜索，不改变为双目标 sampler。
这表示对两套划分协议等权，不表示对每一种水草根数等权。

`MAPE_D` 是总阻力绝对相对误差的平均值乘以 100，单位为百分比；只计算真实总阻力
大于项目既有阈值 `1e-6 N` 的样本。脚本同时保存有效数量和 `MAPE_coverage`（有效比例）。
零标签不参与 MAPE，但仍按主训练器既有方式参与训练。无有效 MAPE 或非有限预测的组合不参与最优排名。

这些外层留出折被反复用于选择超参数，因此在这里属于**搜索评估集**；不能再把其最优
分数解释为独立最终测试成绩。正式泛化报告应另保留未参与搜索的数据。
如希望仅用各折内部 validation 选参数，可在新的搜索目录使用 `--score-split validation`；
这种口径与原 CV aggregate 不同，而且同一样本可能在不同折的 validation 中重复出现。

每折的最佳 epoch 仍按主训练器的稳定化相对 MSE 选择；超参数组合之间按 MAPE_D 排名。
脚本固定两套划分、训练种子、训练预算、训练子集标准化和损失分母拟合方式。

## 每套参数的多个训练种子

`tune.py` 顶部的 `DEFAULT_TRAINING_SEEDS` 是可编辑的默认种子列表：

```python
# 所有超参数组合都使用同一份列表，分别训练并保存结果。
DEFAULT_TRAINING_SEEDS = (20261026, 20261027, 20261028)
```

`base.yaml` 的 `seed` 或 CLI 的 `--seed` 继续决定固定数据划分和参数提议随机序列；
训练种子只改变模型初始化、训练洗牌和 Dropout 等训练随机性。
每折实际种子为 `(training_seed + fold) % 2**32`，会同时记录列表种子和实际折种子。
改变种子列表需要使用新搜索目录，避免混用不同次数尝试得到的最优分数。

也可在命令行指定，例如 `--training-seeds 42 43 44`；只用一个种子时传一个整数即可。
同一套参数仍然只有一个 trial，所有种子结果存入该 trial 的 `seed_results`，
`best_seed` 表示用于优化目标的种子。完整成功的 trial 必须完成所列种子的全部折。
例如三个训练种子、两种协议各五折，完整评价一套参数最多需要 30 次单折训练。

## 帕累托报告与图片

帕累托前沿同时最小化 `sample.MAPE_D` 和 `plant_count.MAPE_D`：如果另一个结果的
两项误差都不更大、且至少一项严格更小，前一个结果就被支配。未被任何结果支配的
完整结果全部列入前沿；同坐标的不同参数或种子仍保留各自记录。

根据本次选择，前沿比较**所有完整的“参数组合＋训练种子”结果**，不限于每套参数
最后选中的最佳种子。一个 trial 尚未全部结束，但其中某个种子已完成两套协议的全部折，
该种子也能进入前沿。部分折结果、NaN/Inf 不进入前沿。
中断重试出现的同参数、同种子、同分数重复记录合并为一个解，`trial_numbers` 保留来源编号。

`best_so_far.json` 保留原有顶层单目标最优信息，新增：

| 字段 | 含义 |
|---|---|
| `best_seed` | 当前最优 trial 使用的训练种子 |
| `seed_results` | 当前最优 trial 的所有种子结果 |
| `evaluated_seed_count` | 已完整评估且去除恢复重复记录后的参数与种子结果数 |
| `pareto_count` | 非支配解数量 |
| `pareto_front` | 所有非支配解，包含 trial、seed、两项 MAPE、参数和配置路径 |

每完成一次单折训练，更新同目录 `pareto_front.png`：横轴为 sample 的 MAPE_D，
纵轴为 plant_count 的 MAPE_D，灰色是全部完整种子结果，蓝色是前沿。
没有完整结果时显示等待提示；JSON 和 PNG 均通过临时文件原子替换。

## 探索新组合

默认以约 70% 的概率使用 TPE，以约 30% 的概率使用 Random Search：

- TPE 根据已完成组合的分数优先尝试更有希望的区域。
- Random Search 在整个指定范围随机抽样，持续探索其他区域。
- 开头的 10 组用于积累搜索和剪枝所需的历史；若原配置在空间内，先评价原配置。
- 已记录的相同参数提议会跳过训练；默认包含连续参数，因此不会很快耗尽组合。

提高探索比例，或临时完全随机探索：

```powershell
python -m model.tune --random-fraction 0.5
python -m model.tune --random-fraction 1
```

探索比例可以在恢复时调整，已有结果继续生效。它是每次提议的概率，短期组数比例可能波动。
要扩大参数范围，请编辑 `model/configs/tuning.yaml` 后运行原命令。脚本会在同一数据库中新建 study，继承旧试验的编号、参数、分数和恢复进度。历史 trial 可供 TPE 选参，已完成的折可继续复用。

搜索空间支持三种描述；参数路径以 `model.` 或 `training.` 开头：

```yaml
# categorical：从列出的层数中选择。
model.n_layers:
  type: categorical
  choices: [1, 2, 3, 4, 6]

# float：在两个端点之间连续抽样；log 表示按数量级抽样。
training.learning_rate:
  type: float
  low: 0.00001
  high: 0.002
  log: true

# int：在整数范围中抽样，step 是相邻允许整数之间的步长。
model.global_hidden_dim:
  type: int
  low: 32
  high: 128
  step: 32
```

传入自定义空间：`python -m model.tune --search-space 自己的空间.yaml --output-dir output/另一次搜索`。
支持 `HydroTransformerConfig` 中的大部分结构参数；输入维度、物理归一化基准和
`predict_coefficient` 固定，防止同一次搜索混用不同数据契约。
训练参数开放学习率、权重衰减、batch 大小和梯度裁剪；loss、epoch 预算与划分固定。
`ffn_multiplier` 是专用派生参数：`ffn_dim = d_model × ffn_multiplier`，不能同时搜索 `model.ffn_dim`。
不合法的注意力维度会记录失败并跳过，不会启动训练。

## 提前淘汰和中断恢复

剪枝是在调参时提前停止前景较差的组合。为保持主训练器独立，剪枝只发生在折与折之间：
先完成 sample 第 0 折和 plant_count 第 0 折，再完成下一对，以此类推。
每一对折都会先让全部训练种子完成，再进行阶段比较。默认至少完成两对，并已有
10 组完整试验，才让 TPE 组使用所有种子中最佳的阶段平均分与历史同进度结果比较。
随机探索组始终完整评价，给较少探索的区域保留机会。

关闭剪枝：`python -m model.tune --no-pruning`。
被剪枝组合保留部分分数，状态为 `PRUNED`；部分分数不进入当前最优排名。

每完成一折立即原子保存结果。按 Ctrl+C 或进程异常结束后：

1. 已完成的组合不再训练。
2. 中断组合按训练种子分别复用已完成折，不会复用另一个种子的结果。
3. **中断时未完成的那一折从头训练，不从某个 epoch 续训。**
4. 同一组合补齐后继续提议新参数；旧中断记录和重试来源都保留。

Optuna 的 SQLite 数据库保存参数和试验状态；不依赖主训练器现有 epoch 恢复逻辑。
旧 RUNNING 记录恢复时标为 FAIL，并排队生成关联的新试验编号，避免使用 Optuna 私有接口。
Ctrl+C 留下的记录在导出表中显示 INTERRUPTED；强制结束留下的旧记录可能显示 FAIL。
一组训练异常会保存完整错误并继续下一组；数据或搜索身份等启动错误会直接报错。

## 结果文件

默认结果位于 `output/hyperparameter_search/`，与正式训练目录独立：

| 文件 | 含义 |
|---|---|
| `study.sqlite3` | 持久化搜索数据库；恢复必需 |
| `search_manifest.json` | 数据、训练代码、空间、预算和两套固定划分；恢复身份检查 |
| `trials.csv` | 每组参数、状态、两项完整/部分 MAPE、平均分数、耗时和错误 |
| `trials/trial_XXXXXX.json` | 单个试验的完整记录、分组覆盖率和阶段分数 |
| `best_so_far.json` | 当前单目标最优信息及所有完整种子结果的帕累托前沿 |
| `pareto_front.png` | 每次单折训练完成后刷新的双目标散点图 |
| `evaluations/参数摘要/config.yaml` | 此组合实际使用的完整配置，不改写基础配置 |
| `evaluations/参数摘要/seed_种子/config.yaml` | 这个种子的完整配置，另记录固定划分种子 |
| `evaluations/参数摘要/seed_种子/协议/fold_N/result.json` | 已完成折的恢复记录、指标及种子元数据 |
| 同目录 `predictions.csv` | 逐样本总阻力预测，可复核 MAPE |
| 同目录 `history.json/csv`、`loss_curve.png` | 主训练器生成的训练历史 |
| `errors/trial_XXXXXX.txt` | 异常堆栈 |

默认清理各折 `best.pt` 和 `last.pt`，避免无限搜索积累大量权重文件；不会清理结果和预测。
如果确实需要保留所有候选的权重，可从启动时指定 `--keep-checkpoints`。
已清理的旧权重不会因后来开启此参数而重新生成。

CSV 若在 Excel 中打开导致文件被锁，Windows 可能拒绝替换；请关闭该文件后恢复运行，
或者查看单条 JSON。数据库和每折结果是恢复依据，CSV 是可以重新导出的查看表。

有限运行用于调试：`python -m model.tune --max-trials 2`；该限制只作用于本次启动。
查看全部命令行参数：`python -m model.tune --help`。

CSV 原列继续保留；`sample_mape`/`plant_count_mape` 属于最佳种子的整组结果，
`completed_pairs` 是各训练种子都完成的共同折对进度，`training_seconds` 合计所有种子。
新增 `best_seed`、`completed_seeds`、`training_seeds_json`、`seed_results_json` 四列。
各 trial JSON 的 `details.seed_results` 同时提供所有种子的完整与阶段分数。
# 力矩 R² 持续搜索

在项目根目录执行 `python -m model.tune_moment`。默认先尝试 base.yaml，再由 Optuna 根据验证集决定系数 R²（越大越好，允许负值）持续选参。按 Ctrl+C 停止，用相同命令恢复已完成的尝试；中断的尝试不计分。短流程测试：`python -m model.tune_moment --epochs 1 --folds 2 --max-trials 1 --output-dir output/moment_smoke`。

global_input_dim 固定为 3（即使输入 YAML 指定其他值），不进入 Optuna 参数表；其余 model 字段参与搜索；只有 soft 方向模式才搜索惩罚强度和函数，关闭相对值时不搜索其条件开关。联合搜索 training 中的镜像增强、批大小、学习率、权重衰减、梯度裁剪、相对损失分母分位数、训练轮数上限和早停耐心。--epochs 是各候选的硬上限；早停耐心超过候选轮数时等价于不提前停止。训练器目前只支持一种总阻力损失和分母策略，设备、进程数、日志与存档频率固定。默认首次固定留出约 20% 样本，不参与调参。其余样本内部交叉验证，每折训练子集再分出阻力早停集；最终把内部各折的力矩预测拼起来计算一次 R²，不平均各折 R²。

按网格中心、格距 0.075 m 计算：逐株预测阻力按比例分配实测 FX_0，取 −ΣyFx，与原始 TZ 比较。单位暂按 N·m，符号默认不翻转；可凭独立标定固定 `--tz-scale` 与 `--tz-sign`，不可根据搜索分数挑符号。此指标不是完全脱离实测总力的预测，也不含横向力贡献。用于选参的 TZ 不再是独立物理验证；请保留 manifest.json 中的 holdout_ids 供最终单次验证，不要直接用全量数据重训后再评这些点。

输出目录默认为 output/moment_r2_joint_search_3d：study.sqlite3 保存每次尝试，best.json 与 best_config.yaml 保存当前最优分数以及对应的模型与训练配置，不保存训练权重；历史数据或几何、标定和预算变化时请换目录。这里只实现按样本留出，不代表未见植株构型泛化。
