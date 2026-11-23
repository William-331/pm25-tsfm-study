# 北京 PM2.5 预测：平均预测最准的模型，高污染时也最准吗？

这个程序从一个监测站最近 **72 小时的 PM2.5 浓度**出发，让六种方法分别预测 **1、6、12、24 小时后**的浓度，再把预测值与当时的真实观测逐一比较。我们关心两个问题：只看高污染小时，表现最好的还是同一个模型吗？换到北京其他监测站，原来的结论还成立吗？

[项目论文](reports/final_report/Final_Report.pdf) · [答辩 PPT](reports/presentation/Sky_Clouds/PM25_Sky_Clouds.pptx) · [中文讲稿](reports/presentation/Sky_Clouds/Presentation_Notes_ZH.md) · [代码仓库](https://github.com/William-331/pm25-tsfm-study)

## 先看程序实际预测了什么

下面是演示脚本的一组真实输出。预测发出时间是 **2013 年 1 月 3 日 23:00**，当时最新的观测是 **40 μg/m³**。两行预测用的是同一段历史；不同的是要预测哪个时刻。表中浓度单位均为 μg/m³。

| 预测时距 | 目标时刻 | 持续性基线 | 日周期基线 | HistGB | LSTM | 后来实测 |
|---|---|---:|---:|---:|---:|---:|
| 1 小时 | 1 月 4 日 00:00 | 40 | 23 | 42.73 | 42.17 | 37 |
| 24 小时 | 1 月 4 日 23:00 | 40 | 40 | 75.52 | 73.28 | 204 |

“持续性”假设浓度保持在当前的 40；“日周期”取目标时刻前一天同一小时的浓度，所以两种基线在 24 小时时必然相同。最后一列是用来评分的答案，发出预测时模型看不到它。在这个例子里，树模型和 LSTM 都预测了浓度会上升，但都低估了升幅。要判断哪种方法更准，程序会在所有可评分的小时上重复这个比较。

## 数据怎样变成论文里的结果

1. **从小时记录得到预测样本。** 程序按时间排列每个站点的观测，每向前移动一小时，就尝试取截至当前时刻的连续 72 个浓度值。历史中有缺值就跳过这个起点；若只有某个未来时刻缺少实测值，就不为那个时距评分。模型只接收 PM2.5 历史；原始文件中的气温、风向等气象字段不参与预测。实现见[样本构建代码](src/data/sample_builder.py)。
2. **在原站开发六种方法。** [UCI 381](https://doi.org/10.24432/C5JS49) 提供 2010–2014 年北京单站观测。两种基线直接按规则预测。HistGB 从历史序列提取特征，PyTorch LSTM 按时间顺序读取序列；这两个模型用 **2010–2012 年**的数据训练，用 **2013 年**验证误差选择各时距的配置。TimesFM 2.5 和 Chronos-2 直接加载预训练模型，不用北京标签更新权重。见[模型实现](src/models/)和[训练与选择脚本](experiments/trained_models/)。
3. **在原站比较日常与高污染表现。** 固定模型后，用 **2014 年**的数据比较六种方法。程序先计算所有可评分小时的平均绝对误差（MAE），再分别计算实测浓度 **>218** 和 **>274 μg/m³** 的小时的 MAE。这两个阈值是原训练集的第 90、95 百分位数。原站还评估了污染过程是否被检测到，以及预测是否早于事件开始。见[原站预测与指标](results/final/20261110T155715Z/)；论文另有记录此前查看测试结果及修正 LSTM 的经过。
4. **换站点，检查结论能否迁移。** 第二个数据集 [UCI 501](https://doi.org/10.24432/C5RK5G) 只用于外部验证。程序对北京 **12 个站点**的 **2015、2016 年**分别建窗，不跨站、不跨年，沿用原模型、标准化参数和高污染阈值。每个模型得到相同的 514,489 个可评分样本。为避免记录更多的站点主导结果，先把每站两年的样本合并算 MAE，再对 12 个站的 MAE 等权平均。见[外部验证协议](docs/EXTERNAL_EVALUATION.md)。

**程序发现了什么？** 在外部站点预测 24 小时后的浓度时，LSTM 的总体 MAE 是 **53.64**，低于持续性基线的 **55.38**；只看实测值 >218 μg/m³ 的小时，LSTM 的 MAE 却是 **171.72**，高于基线的 **131.30**。逐站比较，LSTM 在 12 站中有 11 站出现这种反转，HistGB 有 9 站。另一项结果没有迁移：原站 6 和 12 小时高污染预测的领先者是 Chronos-2，外部站点平均后则是持续性基线。[各模型误差表](results/external/uci501_2015_2016/tables/macro_metrics.csv)给出四个时距的完整结果，[逐站对照表](results/external/uci501_2015_2016/tables/ranking_reversal.csv)可以查看每个站点。

## 怎样运行，运行后看什么

在仓库根目录打开终端，使用已激活的 Python 虚拟环境。下面两条命令会安装演示所需依赖，然后读取随仓库提供的树模型和 LSTM 检查点：

```powershell
python -m pip install -r requirements-core.txt
python scripts/demo.py
```

演示脚本在 2013 年验证集上运行**四种方法**：两个基线、HistGB 和 LSTM。它对 32 个“预测起点＋时距”组合做预测，在终端显示前 12 行，并把树模型和 LSTM 的输出与已保存的验证预测对照。看到 `PASS: four model interfaces, 32 Validation requests, no retraining or Test evaluation.` 即表示演示通过。正式实验比较的**六种方法**还包括 TimesFM 2.5 和 Chronos-2；查看它们的结果不需要下载大模型。

| 你想做什么 | 在仓库根目录运行 | 结果在哪里 |
|---|---|---|
| 复核原站六模型的分数 | `python scripts/verify_results.py` | 从保存的 161,106 条预测重算回归、超阈值分类、污染事件和提前量指标；终端打印核对结果。 |
| 复核 12 站外部实验 | `python scripts/external_evaluation/verify_saved.py` | 检查 144 个预测文件，从 3,086,934 条预测重算 2,592 行回归指标及站点平均值。通过后打印 `"status": "passed"` 并写入 [Verification.json](results/external/uci501_2015_2016/Verification.json)。这一步单独运行只需 NumPy 和 pandas。 |
| 检查代码逻辑 | `python scripts/run_checks.py`，再运行 `python scripts/external_evaluation/test_external.py` | 分别运行原项目检查和外部接口检查；终端显示通过或失败。 |

**需要重新训练或运行基础模型时：** [开发脚本](experiments/trained_models/)分别负责 HistGB、LSTM 的训练与预训练模型推理。运行开发脚本前将 `PYTHONPATH` 设为仓库根目录（PowerShell：`$env:PYTHONPATH = (Get-Location).Path`）。基础模型另需安装 `requirements-tsfm.txt`，运行 `python scripts/download_pretrained.py` 恢复指定版本的权重；见[基础模型环境说明](docs/TSFM_SETUP.md)与[外部推理步骤](docs/EXTERNAL_EVALUATION.md)。已有正式预测可直接复核；原站最终测试入口已封存，外部推理入口会跳过已完成且校验通过的任务。

**环境与数据溯源：** 实验机使用 Windows 11、Python 3.14.5、PyTorch 2.15.0 和 RTX 5070；[环境快照](environment/requirements-recorded.txt)记录了当时的版本。原站训练使用 43,824 行的完整小时表；仓库同时保留较短的原始副本和 38 列派生表，用途及一致性核对见[预处理说明](docs/PREPROCESSING_RECONSTRUCTION.md)。两个数据集均由 Song Chen 通过 UCI 发布。论文与答辩以本页顶部链接的版本为准。
