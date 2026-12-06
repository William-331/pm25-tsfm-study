# 两个基础模型的输出层微调：复现说明

这是原项目之后新增的一轮实验，保留原站和外部验证的冻结结果。更新的是预训练模型原有预测层的部分权重，不是将原预测值再拟合一条校准曲线。TimesFM 调整点预测分支残差投影中的四行权重；Chronos-2 调整四个时间位置的残差投影，对同一位置的所有分位数共享一组改变量。只评价点预测，没有检验概率校准。原始大权重保持不变，使用时在内存中加载并合并小型补丁。

**目录。** `code/` 含训练、冻结后评估、汇总、权重合并与演示；`code/protocol.json` 是训练前固定的方案；`run/` 中含两个小权重文件、2013年候选配置及选择记录、训练冻结文件、25个分区的逐样本结果与汇总。`run/tables/primary_24h.csv` 是主要比较表，`paired_comparison.csv` 覆盖四个时距。`predictions/` 中每行包含同一样本的真实值、持续性预测、两个模型微调前后的预测。MAE 单位为 μg/m³。外部汇总先在站内合并两年，再等权平均12站。

**环境。** 本实验使用原项目 `.venv-gpu` 及原始权重，两份大权重的 SHA-256、Python、库和 GPU 版本见 `run/freeze.json`。从仓库根目录启动 PowerShell，然后使用下面的命令。

```powershell
$env:PM25_PROJECT = (Get-Location).Path
Set-Location './supplemental_studies/foundation_head_v1'
$pythonExe = Join-Path $env:PM25_PROJECT '.venv-gpu/Scripts/python.exe'
$env:PM25_RUN = (Resolve-Path './run').Path
& $pythonExe ./code/demo_tuned.py
& $pythonExe ./code/summarize.py
```

`demo_tuned.py` 在验证集上用两个模型各自的原始库接口演示微调前后四个时距的预测。`summarize.py` 校验预测文件哈希，再重算 MAE 并对照原项目已保存的基线。全量复跑另设新的输出目录，避免覆盖交付的结果：

```powershell
$env:PM25_RUN = Join-Path (Get-Location).Path 'new_run'
& $pythonExe ./code/train.py
& $pythonExe ./code/evaluate.py
& $pythonExe ./code/summarize.py
```

训练脚本只读取原项目的数据访问层返回的训练和验证分区。两个模型均冻结后，评估脚本才通过原项目接口读取 2014 年，并读取 UCI 501。原项目的训练、最终评估入口和权重文件未被改写。训练与复核都未把评估成绩反馈到模型选择。两个原评估集的历史零样本结果已知，本次是后续实验，不是首次盲测。
