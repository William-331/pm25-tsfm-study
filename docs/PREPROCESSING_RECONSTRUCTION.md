# 数据预处理与模型输入流程

核对日期：2026-11-16

本文整合原始数据到已有特征表的处理、正式数据划分、样本筛选、各模型输入转换和对应代码。描述以当前六个模型及其已保存实验为准，可作为最终报告数据预处理部分的依据。

## 整体流程

```text
完整原始 CSV
  ├─ 已有特征表路径：字段整理、缺失标记、周期编码、滞后和滚动均值
  │                    → air_clean(1).csv，43,824 行 × 38 列
  │                    → 时间戳和 PM2.5 与原始数据逐行相同
  │
  └─ 当前正式实验路径：解析原始字段、校验小时网格
                       → 按年拆分 Training / Validation / Test
                       → 分区内构造无缺失的 72 小时 PM2.5 窗口
                       → 统一预测请求，未来目标单独保存
                       → 基线 / 树模型特征 / LSTM 标准化 / TSFM 输入
                       → 预测后关联有效目标并评分
```

现有冻结运行入口没有直接读取已有特征表的全部 38 列；它从原始数据拆分文件读取 PM2.5。审计已验证：从已有特征表选取 `datetime, pm25`，映射为正式字段 `timestamp, pm2.5`，再按相同规则构造样本，所有正式输入窗口均与原始数据路径完全一致。因此两段流程已在数据来源和样本上衔接，但不能把未输入模型的天气、周期或旧滞后列写成正式模型特征。

本次整合只补充代码审计和文档，没有向已冻结模型新增特征、重新训练或更换正式结果。

## 结论

已根据完整原始 CSV 和现有 `data/processed/air_clean(1).csv`，重建出能复现现有数据表的预处理实现。全表共 43,824 行、38 列、1,665,312 个单元格，在绝对数值容差 `1e-10` 下全部一致。时间戳、字符串、整数标记和缺失位置一致。

这属于根据数据结果独立重建的实现，不能称为找回了同学的原始程序。仅凭两份数据无法恢复模型训练代码、训练参数或训练后进行的其他筛选步骤。

## 对比了哪些数据

| 文件 | 用途及结论 |
| --- | --- |
| `data/raw/PRSA_data_2010.1.1-2014.12.31(1).csv` | 完整源数据，43,824 行、13 列。工作目录原先缺失，已从本地 Git 的 HEAD 恢复原始字节，并核对了现有实验配置中的 SHA-256。没有重新下载。 |
| `data/processed/air_clean(1).csv` | 同学提供的特征表，43,824 行、38 列。作为只读对照，没有覆盖或修改。 |
| `data/raw/PRSA_data_2010.1.1-2014.12.31.csv` | 另一个不完整版本，38,780 行，不能替代完整源数据。本次重建使用完整版本。 |

完整源数据 SHA-256：

```text
4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c
```

现有特征表 SHA-256：

```text
2467f964578ecbbdc3fe723260c98bded0ed08eaed7c55ce952fea9c3ff9e9b0
```

## 已验证的处理规则

| 步骤 | 可复现的规则 | 核对依据 |
| --- | --- | --- |
| 时间处理 | 用 `year, month, day, hour` 构造 `datetime` | 两份数据的时间戳、行序、覆盖范围逐行相同；没有删除时间行。 |
| 列处理 | 删除 `No`，把 `pm2.5` 改名为 `pm25`，按现有表的顺序输出 | 源数据 13 列变为特征表 38 列。 |
| 数值保留 | PM2.5、露点、温度、气压、累计风速和雨雪数值保持原样 | 全部对应数值和缺失位置相同。PM2.5 原始范围 0–994；没有可观察到的数值替换、缩放或截断。 |
| 风向 | 标签转为大写，实际变化是 `cv → CV` | 9,387 行发生这一变化，其他风向值保持相同；没有进行 one-hot 编码。 |
| 缺失标记 | 对 `pm25, DEWP, TEMP, PRES, cbwd, Iws, Is, Ir` 生成 `<列名>_isna = isna().astype(int)` | 8 个标记列逐行匹配。原始天气字段没有缺失，因此无法判定原程序对假设中的天气缺失会如何处理。 |
| 小时周期 | `sin(2π×hour/24)` 和 `cos(2π×hour/24)` | 两列全部匹配。 |
| 月份周期 | `sin(2π×month/12)` 和 `cos(2π×month/12)` | 使用月份 1–12，而不是 `month-1`；两列全部匹配。 |
| 星期 | `datetime.dt.day_of_week`，星期一为 0 | 全部匹配。 |
| 滞后特征 | `pm25.shift(k)`，`k = 1, 2, 3, 6, 12, 24, 48` | 7 列全部匹配，缺失随位移保留。 |
| 滚动均值 | `pm25.shift(1).rolling(w, min_periods=1).mean()`，`w = 3, 6, 12, 24` | 4 列全部匹配。先移一行，窗口不含当前目标；窗口内缺失值被跳过，至少有一个有效值即可计算。 |
| 可训练标记 | `pm25.notna().astype(int)` | 41,757 行为 1，2,067 行为 0；与该规则完全相同。 |

PM2.5 的 2,067 个原始缺失值全部保留，没有观察到插值、前向填充或后向填充。文件名中的“clean”不能理解为全表无缺失。

原始数据本来就按小时有序、没有重复时间戳。因此不能根据结果判断原程序是否执行过排序、去重或其他对本数据没有影响的操作。重建代码验证时间顺序和完整小时网格，遇到无序、重复、缺时的输入会报错。

## 训练前必须理解的区别

### `pm25_trainable` 不是完整输入检查

41,757 个标记为 1 的行中，仍有 2,922 行缺少至少一个已有滞后或滚动特征。目标和这些特征全部有效的行数是 38,835，但这只是对现有列的统计，不代表应该采用这一筛选作为新训练规则。

例如第一条有效 PM2.5 记录的标记是 1，但它的历史特征仍为空。若模型要求无缺失的输入，需要另行定义输入窗口的有效性；不能仅依赖此标记。

### 历史特征跨年连续计算

该特征表没有在 2012/2013 或 2013/2014 边界重置历史。边界行仍使用前一年已经发生的观测。这些公式只使用过去数据，跨年本身不等于未来信息泄漏，但它与本项目当前正式实验“不跨分区构造 72 小时窗口”的规则不同。

### 避免把目标当输入

每行的 `pm25` 是该小时实际观测；滞后和滚动特征只用更早小时。若预测同一行的 PM2.5，`pm25` 本身不能放进输入。若从预测起点预测未来第 h 小时，需要显式对齐未来目标，不能把文件中的一行自动理解为多步预测样本。

### 不替换已冻结的实验流程

当前正式树模型、LSTM、TimesFM、Chronos-2 使用的是 `data/splits/` 和统一的 72 小时预测请求，没有使用这份旧特征表。此次仅新增独立重建脚本和审计说明，并恢复缺失的原始数据；没有修改模型、正式预测、冻结配置或 `src/`、`experiments/` 中的代码。

## 已保存的实现和验证记录

- `scripts/reconstruct_preprocessing.py`：生成 38 列特征、全表核对、可选输出新 CSV、合成数据自检，并通过 `verify_model_inputs` 衔接正式分区与模型输入。
- `results/data_audit/preprocessing_reconstruction.json`：`comparison` 保存 38 列逐列核对；`formal_pipeline` 保存分区完整性、窗口等价性、样本数量、树特征维度、LSTM 参数和训练阈值核对。

在项目根目录运行：

```powershell
$py = '.venv-gpu\Scripts\python.exe'

# 用合成数据检查缺失处理、时间对齐、未来值不改变历史特征等行为
& $py scripts\reconstruct_preprocessing.py --self-test

# 对完整源数据重新构造特征，并与现有 air_clean(1).csv 比较
& $py scripts\reconstruct_preprocessing.py

# 加上正式分区、全部窗口、树特征维度和保存的 LSTM scaler 核对
& $py scripts\reconstruct_preprocessing.py --verify-model-inputs

# 如需另存审计，指定一个不存在的新文件名
& $py scripts\reconstruct_preprocessing.py --verify-model-inputs --audit-json pipeline_audit_new.json

# 如需保存重建数据，请指定一个新的输出文件名
& $py scripts\reconstruct_preprocessing.py --output data\processed\air_clean_reconstructed.csv
```

旧表重建依赖 pandas 和 NumPy；扩展审计还使用项目环境中的 scikit-learn、joblib 和 PyTorch，以读取保存的本地 LSTM。所有操作均不需要重新训练或再次启动最终评估。默认不写数据文件；指定输出时拒绝覆盖现有文件，重建验证失败则不写 CSV。

## 正式数据划分与缺失处理

| 分区 | 年份 | 原始小时数 | 用途 |
| --- | --- | ---: | --- |
| Training | 2010–2012 | 26,304 | 训练树模型和 LSTM、拟合训练统计量、计算高浓度阈值 |
| Validation | 2013 | 8,760 | 选择候选模型设置 |
| Test | 2014 | 8,760 | 冻结后的最终评价 |

正式路径通过 `NA` 识别缺失值。`src/data/split_data.py` 从年、月、日、小时生成 `timestamp`，按时间排序并拒绝重复或不连续的小时网格。它保存 `train.csv`、`validation.csv`、不含 PM2.5 的 `test_inputs.csv` 和独立的 `sealed/test_labels.csv`，并在 `split_manifest.json` 记录路径、行数和哈希。访问层每次读取前校验哈希。

这里没有随机打乱后划分数据，也没有先删掉缺失小时再压缩时间轴。原始 PM2.5 和缺失标签继续保留；不做全局插值、前向填充或后向填充。样本阶段要求连续 72 个历史小时全部为有限值，历史窗口中任何一个 PM2.5 缺失就不创建该窗口的预测请求。

对于未来目标，训练排除缺失标签；验证和测试仍向模型请求预测，返回预测后才排除缺失目标对应的评分行。这样模型预测时无法从请求列表推断未来标签是否存在。

“保留原始行”与“筛选完整预测窗口”是不同阶段。仅按旧表 `pm25_trainable=1` 筛选行，既不能替代窗口检查，也不能保证未来 h 小时的目标有效。

## 从小时序列到正式样本

设预测起点为 t，预测时长 h ∈ {1, 6, 12, 24}：

```text
X_t = [y(t-71), ..., y(t-1), y(t)]
target = y(t+h)
```

输入包含预测起点已经观测到的 y(t)，不包含未来目标。输入和目标必须位于同一分区。Training 内部可以跨 2010/2011 和 2011/2012 年界；不能跨 2012/2013 或 2013/2014 分区边界。

`build_samples` 保存预测起点、目标时刻、时长、输入起止、目标有效标记和历史数组。`make_requests` 将其转换为只读 `ForecastRequest(origin, horizon, context)`，未来目标和有效标记由评估层单独保存。`run_forecaster` 先调用模型，再关联真实目标并筛选可评分行。

重新运行正式样本构造器得到以下数量，每格为“预测请求数 / 有效目标数”。训练使用后者；验证和测试向模型传入前者，评分使用后者。

| 分区 | 1 小时 | 6 小时 | 12 小时 | 24 小时 |
| --- | ---: | ---: | ---: | ---: |
| Training | 18,332 / 18,271 | 18,327 / 18,144 | 18,321 / 18,026 | 18,321 / 17,845 |
| Validation | 6,628 / 6,604 | 6,628 / 6,584 | 6,628 / 6,579 | 6,628 / 6,572 |
| Test | 6,768 / 6,747 | 6,763 / 6,715 | 6,757 / 6,700 | 6,745 / 6,689 |

从原始数据及旧表的 PM2.5 列分别构造的全部 12 组样本，其元数据和 72 小时输入数组均一致。

## 六个模型的输入转换

### Persistence 和 Seasonal Naive

均接收相同的原始单位 72 小时历史，不拟合 scaler。Persistence 使用 y(t)；Seasonal Naive 使用 y(t+h-24)，该值仍在历史窗口内。当 h=24 时两者相同。

代码：`src/models/baselines/naive.py::persistence / seasonal_naive`。

### HistGradientBoosting

每个时长一个模型。从完整窗口提取 18 个特征：8 个观测值 y(t)、y(t-1)、y(t-2)、y(t-5)、y(t-11)、y(t-23)、y(t-47)、y(t-71)，以及截至 t 的最近 3、6、12、24、72 小时的均值和总体标准差，共 10 个统计量。矩阵形状为 `(样本数, 18)`；标准差使用 `ddof=0`。

不使用气象变量、周期编码或项目级标准化。这不是“72 个滞后特征”，也不是直接使用旧表的 7 个滞后列。正式窗口统计包含 y(t)，因为预测目标在 t+h；旧表的均值列描述当前行之前的历史，所以先 `shift(1)`。

代码：`src/models/trained/hist_gradient_boosting.py::context_features`。

### LSTM

每个时长一个 LSTM。有效训练窗口和标签先转为 `float32`，由该时长有效训练输入矩阵的全部元素拟合均值和总体标准差：

```text
μ_h = mean(X_train,h)
σ_h = std(X_train,h, ddof=0)
X_scaled = (X - μ_h) / σ_h
y_scaled = (y - μ_h) / σ_h
```

输入矩阵包含重叠窗口，同一历史观测可以出现多次，因此与对原始 Training 序列只统计一次不完全相同。不同 h 的有效目标不同，各时长分别保存参数。标签使用与输入相同的 μ_h、σ_h，没有单独拟合标签统计量。

标准化后把 `(样本数, 72)` 转为 `(样本数, 72, 1)`。Validation/Test 使用保存的训练参数；输出反标准化回 µg/m³。重算值与当前保存模型中的参数完全一致：

| 时长 | 有效训练样本 | μ_h | σ_h |
| --- | ---: | ---: | ---: |
| 1 小时 | 18,271 | 99.20597076 | 91.38651276 |
| 6 小时 | 18,144 | 99.33700562 | 91.49956512 |
| 12 小时 | 18,026 | 99.51531982 | 91.63491058 |
| 24 小时 | 17,845 | 99.80863953 | 91.79319000 |

代码：`src/models/trained/lstm.py::LSTMMSERowForecaster.fit / predict`。参数随模型保存；访问层的通用 `fit_training_target_scaler()` 不是当前 LSTM 的参数来源。

### TimesFM 2.5 和 Chronos-2

接收原始单位、长度为 72 的 PM2.5 历史数组，不输入旧表的额外特征，不在目标序列上拟合模型参数。TimesFM 包装器显式设置 `normalize_inputs=True`，由模型库处理输入归一化；Chronos-2 包装器直接调用官方推理接口，没有添加项目级 scaler。不能据此声称模型库内部完全没有标准化。

包装器取所需时长的点预测或中位数，以原始浓度单位参与评分。代码：`src/models/tsfm/timesfm.py::TimesFMForecaster`、`src/models/tsfm/chronos2.py::Chronos2Forecaster`。

## 高浓度阈值与数据边界

Q90=218 µg/m³、Q95=274 µg/m³ 只从全部有效 Training PM2.5 观测计算，不是从筛选后的 72 小时窗口、Validation 或 Test 计算。阈值不用于删除训练样本，仅用于高浓度评价分组和事件判定。代码：`src/evaluation/event_metrics.py::training_quantile_thresholds`。

隔离通过拆分文件、哈希、访问接口、只读预测请求和静态测试实现，不是操作系统权限隔离。2014 年早期描述统计曾被查看，Test 也存在先前评估后修正 LSTM 的历史；此次输入等价性审计不消除这些既有局限，也没有重新运行最终评估。

## 代码位置与核心片段

| 阶段 | 实际代码和函数 |
| --- | --- |
| 旧表重建和全表验证 | `scripts/reconstruct_preprocessing.py::reconstruct_features / compare_frames` |
| 与正式输入衔接的验证 | 同一脚本中的 `verify_model_inputs` |
| 配置和源文件哈希 | `src/data/config.py::load_config / verify_canonical_file` |
| 按年拆分并保存哈希 | `src/data/split_data.py::_read_canonical / build_split_tables / main` |
| 受控分区读取 | `src/data/data_access.py::load_partition` |
| 构造 72 小时窗口和未来目标 | `src/data/sample_builder.py::build_samples` |
| 模型和未来标签隔离 | `src/evaluation/harness.py::make_requests / run_forecaster` |
| 树模型的 18 个特征 | `src/models/trained/hist_gradient_boosting.py::context_features` |
| LSTM 标准化和反变换 | `src/models/trained/lstm.py::LSTMMSERowForecaster.fit / predict` |
| TSFM 输入适配 | `src/models/tsfm/timesfm.py`、`chronos2.py` |

旧表历史特征的核心转换，摘自重建实现：

```python
for lag in (1, 2, 3, 6, 12, 24, 48):
    frame[f"pm25_lag{lag}"] = frame["pm25"].shift(lag)
for window in (3, 6, 12, 24):
    frame[f"pm25_roll{window}"] = (
        frame["pm25"].shift(1).rolling(window, min_periods=1).mean()
    )
frame["pm25_trainable"] = frame["pm25"].notna().astype("int64")
```

正式窗口选择的简化表达，完整检查和元数据见 `build_samples`：

```python
context = values[origin_index - 71 : origin_index + 1]
if not np.isfinite(context).all():
    continue
target_index = origin_index + horizon
if target_index >= len(values):
    continue
target = values[target_index]
# 训练使用有效目标；验证/测试先预测，再按 target_valid 排除评分行。
```

已有特征表与正式序列的等价映射：

```python
clean_series = clean[["datetime", "pm25"]].rename(
    columns={"datetime": "timestamp", "pm25": "pm2.5"}
)
# 在各分区内调用 build_samples，得到与原始数据路径相同的正式输入。
# 冻结入口实际继续读取原始数据生成的 data/splits/。
```

## 最终报告可采用的表述

本研究首先核对原始数据及已有处理表的时间覆盖、字段和缺失情况。已有处理表保留全部 43,824 个小时记录和原始 PM2.5 值，主要增加缺失标记、周期时间编码、滞后特征和过去窗口均值。上述转换已重建并通过逐单元格核对。为保证六个模型在相同信息条件下比较，正式实验选用单变量 PM2.5 序列，而不输入处理表中的全部派生特征或天气变量。数据按 2010–2012、2013、2014 年划分为训练、验证和测试分区，并在各分区内构造截至预测起点的连续 72 小时历史，预测未来 1、6、12 和 24 小时。含缺失历史值的窗口被排除，未来缺失目标不被插补。树模型从统一窗口提取 8 个历史观测和 10 个统计特征；LSTM 使用各时长有效训练窗口拟合的均值和标准差，并将输入组织为 72×1 的序列；两种零样本基础模型通过官方接口接收相同历史上下文。所有预测在输出后才与真实目标关联，高浓度评价阈值只由训练期有效观测计算。

这段表述对应当前保存实验，不意味着恢复了原作者的训练脚本。

## 无法从现有表唯一恢复的内容

- 同学原程序的具体写法、函数结构和执行顺序。
- 原训练所使用的训练/验证/测试划分及随机种子。
- 训练阶段是否又做了删行、插补、归一化、样本窗口构造或类别编码。
- 模型结构、超参数、损失函数和训练轮数。
- 对当前源数据中从未出现的异常、重复或天气缺失情况的处理规则。

可以据此说明“已重建并验证现有特征表的生成过程”。不能据此声称“已恢复原训练实验”。
