# Beijing PM2.5 Forecasting Project

AI 3003 Neural Networks and Deep Learning 课程项目。研究零样本时间序列基础模型（TimesFM 2.5、Chronos-2）在北京历史 PM2.5 高浓度时段是否可靠，并与简单基线和在目标序列上训练的模型（HistGradientBoosting、LSTM-MSE）比较。

- 数据：北京美国大使馆单站逐小时 PM2.5，2010–2014（UCI #381）。
- 划分：Training 2010–2012，Validation 2013，Test 2014。
- 设置：所有模型使用相同的预测起点和 72 小时 PM2.5 历史，预测 1、6、12、24 小时，不使用天气变量。
- 高浓度阈值：Training 的 Q90 = 218 µg/m³，Q95 = 274 µg/m³。

## 当前状态

- 六个模型已冻结，并通过最终评估入口完成 2014 Test 评估：`results/final/20261110T155715Z`。
- 合并结果表：`results/tables/final_test_*.csv`。
- 最终报告初稿：`reports/final_report/Final_Report.docx`（尚未生成 PDF）。

## 目录结构

```text
Project/
├── README.md
├── docs/
│   ├── Course Project.pdf          # 课程要求
│   ├── PROJECT_PLAN.md             # 研究方案
│   ├── DATA_ISOLATION_PROTOCOL.md  # 数据隔离规章
│   ├── DATA_ACCESS_GUIDE.md        # 数据访问模块用法
│   ├── TSFM_SETUP.md               # TimesFM / Chronos-2 环境与权重
│   └── PROJECT_TODO.md             # 实施清单
├── data/
│   ├── raw/                        # 原始数据，不覆盖；只有 split_data.py 可读
│   ├── splits/                     # train / validation / test_inputs（无 pm2.5）及哈希清单
│   ├── sealed/                     # test_labels.csv，只有冻结后的最终评估可读
│   └── processed/                  # 已有特征文件，未经核查，未用于正式实验
├── src/
│   ├── data/                       # 数据拆分、受控访问、样本构造、隔离测试
│   ├── features/                   # 只用过去值的特征
│   ├── evaluation/                 # 统一 harness、回归指标、事件指标
│   └── models/
│       ├── baselines/naive.py      # Persistence、Seasonal Naive
│       ├── trained/                # HistGradientBoosting、LSTM-MSE
│       ├── tsfm/                   # TimesFM 2.5、Chronos-2 零样本包装器
│       └── checkpoint.py           # 带哈希校验的模型保存与加载
├── experiments/
│   ├── experiment_config.json      # 划分、上下文长度、horizon、事件规则、冻结状态
│   ├── baselines/                  # 基线开发实验
│   ├── trained_models/             # 树模型、LSTM、TSFM 的开发实验（只读 Training/Validation）
│   └── final_evaluation/
│       ├── freeze.py               # 冻结与修正冻结（旧记录归档到 freeze_history/）
│       ├── freeze_record.json      # 当前冻结记录
│       ├── run_final_evaluation.py # 唯一可读取 Test 标签的入口
│       └── test_freeze.py
├── results/
│   ├── development/                # 每次开发实验一个目录，含 manifest
│   ├── final/                      # 正式评估输出；当前结果见 freeze_record.json 的 attempts
│   ├── tables/                     # 结果表（final_test_* 为正式结果）
│   ├── data_audit/                 # 原始数据审计与访问日志
│   └── preparation_checks/         # 早期环境检查记录
├── reports/
│   ├── build_final_tables.py       # 从正式评估输出生成结果表
│   ├── final_report/               # 最终报告、生成脚本与图
│   └── progress_report/            # 进度报告 Word、PDF、脚本与图（保留不改）
├── pretrained_downloads_28fa52bdd1fe/  # TimesFM / Chronos-2 本地权重（只读，不执行其中文件）
├── .venv-gpu/                      # 本项目独立的 CUDA 环境
├── notebooks/                      # 空
└── progress_report/                # 仅遗留 Word 临时锁文件
```

`results/final/` 中除当前结果外的目录是被取代的早期评估，保留作记录，不用于结果表和报告。

## 运行

在项目根目录使用项目环境：

```powershell
$env:PYTHONPATH = (Get-Location).Path
$py = ".venv-gpu\Scripts\python.exe"

# 测试
& $py src\data\test_data_isolation.py
& $py src\evaluation\test_harness.py
& $py src\models\tsfm\test_tsfm.py
& $py experiments\final_evaluation\test_freeze.py

# 开发实验（只读 Training/Validation，每次写入新的 results/development/<run_id>）
& $py experiments\trained_models\run_lstm_development.py
& $py experiments\trained_models\run_tsfm_development.py --device cuda

# 结果表、图和报告（报告脚本使用装有 matplotlib 和 python-docx 的 Python）
python reports\build_final_tables.py
python reports\final_report\make_figures.py
python reports\final_report\build_final_report.py
```

`run_final_evaluation.py` 已经完成，不能重复运行。修改任何源代码、配置或模型文件都会使冻结复核失败。

## 环境配置

项目使用两个环境：一个用于 GPU 上的 TSFM 和最终评估，另一个系统 Python 用于生成报告。不要把虚拟环境或本地模型权重提交到 Git；它们已在根目录的 `.gitignore` 中排除。

### GPU 实验环境

- 操作系统：Windows 11 Pro
- GPU：NVIDIA RTX 5070
- Python：3.14
- CUDA PyTorch：`torch==2.15.0+cu132`
- 环境目录：`.venv-gpu/`
- 模型包：`timesfm==3.0.2`、`chronos-forecasting==2.3.2`
- 关键科学计算包：`numpy==2.5.4`、`pandas==3.1.1`、`scikit-learn==1.9.1`、`joblib==1.6.0`
- 模型加载相关包：`transformers==5.22.2`、`safetensors==0.8.0`、`huggingface-hub`、`accelerate==1.15.0`、`einops==0.8.2`

在 Windows PowerShell 中创建并激活环境的示例：

```powershell
py -3.14 -m venv .venv-gpu
.venv-gpu\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0+cu132 timesfm==3.0.2 chronos-forecasting==2.3.2 `
    numpy==2.5.4 pandas==3.1.1 scikit-learn==1.9.1 joblib==1.6.0 `
    transformers==5.22.2 safetensors==0.8.0 accelerate==1.15.0 einops==0.8.2
```

具体 CUDA wheel 的安装源可能因机器和 PyTorch 发布方式而不同；安装后请确认：

```powershell
.venv-gpu\\Scripts\\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

如果重新运行 TSFM 实验，必须先按照 [docs/TSFM_SETUP.md](docs/TSFM_SETUP.md) 下载与记录的 revision 一致的本地权重，并保持 `local_files_only=True`。本项目当前记录的版本是 `timesfm==3.0.2`（其 checkpoint API 对应 TimesFM 2.5）和 `chronos-forecasting==2.3.2`。

### 报告环境

报告脚本使用系统 Python，不要求 GPU：

- Python：`C:\\Python314\\python.exe`
- `matplotlib==3.11.2`
- `python-docx`

用于生成结果表、图和 Word 报告：

```powershell
C:\\Python314\\python.exe reports\\build_final_tables.py
C:\\Python314\\python.exe reports\\final_report\\make_figures.py
C:\\Python314\\python.exe reports\\final_report\\build_final_report.py
```

### 可选：导出完整依赖清单

如果需要在另一台兼容机器上复现实验，可以在已验证的环境中导出依赖：

```powershell
.venv-gpu\\Scripts\\python.exe -m pip freeze > requirements-gpu.txt
```

注意：其中部分包可能包含本机 CUDA 或平台相关版本，不能保证在所有电脑上直接安装成功。

## 注意事项

- 数据隔离由项目代码实现（物理拆分、哈希校验、静态扫描），不是操作系统权限隔离。
- 2014 年的高浓度事件数量曾在进度报告阶段被查看；没有任何模型设置依据这些数字选择。
- 结论只适用于单站历史序列，不代表城市整体或当前的业务预报。
