# 北京 PM2.5 预测：高污染时段的浓度误差与预警

给六种方法相同的 **72 小时 PM2.5 历史**，预测 **1、6、12、24 小时后**的浓度。我们分别问：模型在高污染时**报得准不准**，以及它能不能**提前报出高污染风险**。

[可运行 Demo Notebook](demo/Group21_PM25_Demo_Pipeline.ipynb) · [现场讲解提纲](demo/README_现场讲解.md) · [原站正式结果](results/final/20261110T155715Z/) · [外站结果](results/external/uci501_2015_2016/tables/) · [微调结果](supplemental_studies/foundation_head_v1/run/tables/primary_24h.csv) · [预警规则结果](results/external/uci501_2015_2016/alert_rule_comparison/external_macro.csv)

本仓库提供代码、Demo 和结果核验材料。课程报告、答辩 PPT 和进度报告随 iSpace ZIP 提交。

## 从数据到结论

| 阶段 | 程序做什么 | 主要发现 |
|---|---|---|
| 数据与切窗 | [UCI 381 单站](https://doi.org/10.24432/C5JS49)按时间划分：2010–2012 训练，2013 验证，2014 原站测试。切窗要求 72 小时连续 PM2.5，保留缺测，不把气象数据作为模型输入。 | 原训练集实测浓度的第 90 和 95 百分位分别为 218 和 274 μg/m³。 |
| 原站比较 | 两种简单基线（持续性、日周期）、两个原站训练模型（HistGB、PyTorch LSTM）和两个零样本预训练模型（TimesFM 2.5、Chronos-2）使用同样的窗口。 | 24 小时 HistGB 的总体 MAE 是 **58.76**，比持续性的 **66.07** 低；但实测超过 218 时误差是 **170.24**，高于持续性的 **128.01**。 |
| 外站验证 | 模型、标准化与高污染门槛固定，用 [UCI 501 多站数据](https://doi.org/10.24432/C5RK5G)中 12 站的 2015–2016 年记录评分。先算各站，再等权平均。 | 总体较好、高污染较差的反转在 HistGB **9/12** 站、LSTM **11/12** 站复现。 |
| 轻量微调 | 冻结基础模型，分别适配其原生输出层。在原站训练、用 2013 年数据选择配置，再到原站和外站评分。 | 外站 24 小时高污染 MAE：TimesFM **157.97 → 134.63**，Chronos-2 **147.26 → 141.67**；两者仍高于持续性的 **131.30**。 |
| 分位数预警 | 固定真实事件定义（实测 >218），对相同的零样本 Chronos-2 预测比较 `q50 > 218`、`q50 > 182`、`q90 > 218`。182 只在 2013 年验证集选择。 | 外站召回率 **29.14% / 40.51% / 75.23%**，误报率 **3.60% / 5.89% / 19.87%**。三条规则改变报警决定，不改变模型输出。 |

**高污染 MAE** 用实测值筛选高污染小时，再看浓度误差；**逐小时预警** 用预测值决定要不要报，再用后来观测判断命中和误报。训练数据的 Q90 门槛是固定数值，模型输出的 q90 随预测窗口变化。两种评估回答不同问题。

## 运行 Demo 或核对正式结果

### 先看完整流程：Notebook（CPU）

```powershell
cd demo
python -m pip install -r requirements-demo.txt
python -m jupyterlab
```

打开 `Group21_PM25_Demo_Pipeline.ipynb`，选择 **Restart Kernel and Run All Cells**。默认从原始数据重做清洗、时间划分与切窗，短训练 HistGB 和 LSTM，在 2014 原站和东四站运行预测，并用保存的正式预测重算指标。短训练演示与论文使用的正式结果分开标示。TimesFM 和 Chronos-2 默认使用缓存输出，因此无需下载两份大权重。

### 核对正式结果（CPU）

装好 Demo 依赖后在仓库根目录运行：

| 命令 | 检查什么 |
|---|---|
| `python scripts/demo.py` | 用保存的 HistGB、LSTM 检查点和两种基线，现场跑 32 个验证请求。 |
| `python scripts/verify_results.py` | 从 161,106 条原站正式预测重算浓度、阈值分类、事件和预警提前量指标。 |
| `python scripts/external_evaluation/verify_saved.py` | 核对外站 3,086,934 条归档预测及逐站、站均误差。 |
| `python scripts/verify_finetuning.py` | 校验微调头和 25 个分区的预测，重算外站微调后的主要 MAE。 |
| `python scripts/external_evaluation/compare_chronos2_alert_rules.py --output-dir alert_rule_check` | 在 2013 年验证集选阈值 182，再对 12 站的固定规则重算召回率与误报率。 |
| `python scripts/run_checks.py`；`python scripts/external_evaluation/test_external.py` | 检查数据隔离、训练与评估接口。 |

### 可选：重新运行基础模型（GPU）

使用 CUDA 环境及 [记录的基础模型依赖](requirements-tsfm.txt)。在仓库根目录运行 `python scripts/download_pretrained.py` 获取并核对固定版本的原权重。单模型微调推理入口为 `python scripts/predict_finetuned.py --model timesfm --input supplemental_studies/foundation_head_v1/example_72h.json`，也可把模型换成 `chronos2`。运行冻结外站推理前，另执行 `python scripts/external_evaluation/restore_uci501_archive.py` 恢复 UCI 原始 ZIP 并核对哈希；已解压的 12 个站点 CSV 在仓库中。详见[基础模型设置](docs/TSFM_SETUP.md)、[微调复现说明](supplemental_studies/foundation_head_v1/README_reproduce.md)和[外站评估说明](docs/EXTERNAL_EVALUATION.md)。

## 去哪里找代码

| 目录 | 内容 |
|---|---|
| [`src/`](src/) | 时间划分、样本构建、模型接口和评分。 |
| [`experiments/`](experiments/) | 原站训练、验证选择和冻结后的正式评估。 |
| [`scripts/`](scripts/) | 清洗核验、结果复算、预训练权重下载、外站与预警入口。 |
| [`supplemental_studies/foundation_head_v1/`](supplemental_studies/foundation_head_v1/) | 输出层微调、选择记录、两个小型微调头和正式预测。 |
| [`demo/`](demo/) | 独立可运行 Notebook、课堂依赖和演示用的压缩数据。 |
| [`results/`](results/) | 正式选型与检查点、冻结预测和可重算证据。早期替代运行与旧答辩材料保留在 Git 历史中。 |

原站报告记录了早期测试结果查看及 LSTM 修正，因此 2014 年结果作为已记录的评估，不称为首次盲测。外站使用固定配置；基础模型预训练语料与数据的重叠情况未确定。
