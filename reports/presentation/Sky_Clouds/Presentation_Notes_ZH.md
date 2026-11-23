# 北京 PM2.5 项目汇报讲稿

配套文件：PM25_Sky_Clouds.pptx。英文页面，中文逐页讲稿也已写入 PowerPoint 的演讲者备注。

正式汇报为第 1–17 页，建议用时 14 分 40 秒。第 18–24 页为隐藏的答辩备用页，正常放映跳过；提问时可以在 PowerPoint 的“查看所有幻灯片”中选择。时间为排练目标，需要计时练习。

组号和姓名来自进度报告。提交前核对拼写、补齐学号、实际贡献和教师可访问的代码链接。

## 汇报与论文内容的对应

| 论文要求 | 汇报位置 |
|---|---|
| Abstract | 1–2：主题与研究问题 |
| Introduction | 2：问题与动机 |
| Related works and existing techniques | 3：技术路线与比较范围 |
| Methodology | 4–8：数据、窗口、模型、训练与验证选择 |
| Experimental study and result analysis | 9–16：原站误差、事件和提前量；第 16 页检验跨站迁移 |
| Future work and conclusion | 16–17：跨城市后续实验与结论 |
| References | 23–24：17 条参考资料，相关来源也在各页备注中 |
| Contribution of each team member | 22：按实际情况填写 |

## 排练时间表

| 页码 | 主题 | 建议时间 | 累计 |
|---|---|---|---|
| 1 | Forecasting Beijing PM2.5 during high pollution | 25 秒 | 00:25 |
| 2 | Research question | 45 秒 | 01:10 |
| 3 | Existing techniques and our comparison | 45 秒 | 01:55 |
| 4 | Data and preprocessing reconstruction | 50 秒 | 02:45 |
| 5 | Formal inputs and chronological partitions | 55 秒 | 03:40 |
| 6 | Six models share the same observed history | 50 秒 | 04:30 |
| 7 | LSTM training and prediction | 60 秒 | 05:30 |
| 8 | Validation selects smaller candidates | 50 秒 | 06:20 |
| 9 | Evaluation at three levels | 55 秒 | 07:15 |
| 10 | Overall MAE favors models fitted to Beijing | 55 秒 | 08:10 |
| 11 | The 24-hour ranking reverses during high pollution | 60 秒 | 09:10 |
| 12 | Chronos-2 is competitive at intermediate horizons | 55 秒 | 10:05 |
| 13 | A severe peak illustrates underprediction | 55 秒 | 11:00 |
| 14 | Episode detection weakens at 24 hours | 55 秒 | 11:55 |
| 15 | Advance warnings weaken for isolated episodes | 60 秒 | 12:55 |
| 16 | Which results transfer to 12 Beijing stations? | 65 秒 | 14:00 |
| 17 | Conclusions | 40 秒 | 14:40 |

## 可选的发言安排

下表只建议如何分配汇报时间，不代表任何人的实际项目贡献。每位成员都应按实际要求参与发言。

| 人数 | 按发言顺序分配页码 | 各段预计时长 |
|---|---|---|
| 4 人 | 1–5；6–9；10–13；14–17 | 3:40；3:35；3:45；3:40 |
| 5 人 | 1–4；5–7；8–10；11–14；15–17 | 2:45；2:45；2:40；3:45；2:45 |

## 逐页讲稿

### 第 1 页：Forecasting Beijing PM2.5 during high pollution

建议 25 秒

老师好，我们的项目研究北京PM2.5的小时预测。我们重点关注一个问题：在整体误差较低的模型，遇到高污染时段时是否仍然可靠。我们比较了六种方法，包括自己训练的LSTM，以及两个直接推理的时间序列基础模型。接下来先交代数据和方法，再用实验结果回答这个问题。

资料依据：

- Final_Report.pdf, Abstract and Introduction.

### 第 2 页：Research question

建议 45 秒

空气污染预测的整体平均值可能掩盖高污染小时的失败。因此，我们把研究问题拆成三个层面：第一，模型总体预测得准不准；第二，只看观测浓度较高的小时，误差是否也小；第三，超过阈值的污染过程能否被检测到，以及这种检测是否真的发生在事件开始之前。我们把这三个问题分别计算，避免用一个平均误差替代所有结论。

资料依据：

- [1] WHO, 2021, https://www.who.int/publications/i/item/9789240034228
- Final_Report.pdf, I and IV-B/C.

### 第 3 页：Existing techniques and our comparison

建议 45 秒

相关研究给我们提供了几条技术路线：LSTM通过循环状态学习历史变化，梯度提升树根据历史值和统计特征拟合非线性关系，而TimesFM与Chronos系列把其他序列上学到的参数迁移到当前序列。我们的工作没有提出新网络，而是在相同输入条件下比较这些方法，并增加高浓度、事件和预警的分析。这里的TimesFM论文说明模型家族背景，实际实验使用2.5版本；Chronos实际使用Chronos-2。

资料依据：

- Final_Report.pdf, II.
- [5] https://doi.org/10.1162/neco.1997.9.8.1735
- [7] https://doi.org/10.1214/aos/1013203451
- [12] https://proceedings.mlr.press/v235/das24c.html
- [14] https://arxiv.org/abs/2510.15821

### 第 4 页：Data and preprocessing reconstruction

建议 50 秒

我们使用UCI北京PM2.5数据，覆盖2010到2014年，共43824个小时。其中2067个PM2.5值缺失，占4.72%。项目里还有同学提供的38列处理后表。由于原始处理程序已经丢失，我们对比原表和处理后表，独立重建了字段整理、时间字段、缺失标记、滞后和滚动均值等步骤。重建后1665312个单元格在指定容差内全部一致。这里能证明的是数据转换可复现，不能声称找回了同学原来的训练代码。

资料依据：

- [3] https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data
- scripts/reconstruct_preprocessing.py
- results/data_audit/preprocessing_reconstruction.json
- docs/PREPROCESSING_RECONSTRUCTION.md

### 第 5 页：Formal inputs and chronological partitions

建议 55 秒

正式实验没有把38列全部投入模型，而是从原始数据路径取出PM2.5，再构造相同的72小时窗口。审计证明，改从处理后表提取时间和PM2.5，会得到完全一致的正式窗口。我们按时间把2010到2012年用于训练，2013年用于选择，2014年用于记录评估。缺失值保留在小时网格上，只要历史72小时里有缺失，就不生成这个请求。未来标签在预测结束后才关联，模型看不到未来浓度，也看不到未来标签是否存在。

资料依据：

- Final_Report.pdf, III-A/C.
- src/data/sample_builder.py
- src/evaluation/harness.py
- results/data_audit/preprocessing_reconstruction.json

### 第 6 页：Six models share the same observed history

建议 50 秒

六个模型的信息边界一致，都是当前和之前71小时的PM2.5。持续性基线把当前值直接作为预测，日周期基线使用目标时刻前一天的值，所以24小时处两个基线完全相同。树模型用这72小时算出18个特征，LSTM直接读序列，它们都按预测距离单独训练。TimesFM和Chronos-2保持预训练参数固定。我们所说的零样本，只表示本项目没有用北京标签更新这些参数，不能证明这份公开数据从未出现在预训练中。

资料依据：

- Final_Report.pdf, III-D/G.
- src/models/baselines/
- src/models/trained/
- src/models/tsfm/

### 第 7 页：LSTM training and prediction

建议 60 秒

这是项目里自己训练的深度学习模型。输入形状是样本数乘72乘1，每个预测距离有一个单层LSTM，最后时刻的隐藏状态接线性层。标准化参数只从该距离的有效训练窗口计算，输入和目标用同一个均值与标准差，预测以后再变回原始单位。训练采用MSE和Adam，30轮、批量128、固定种子3003。要注意均值和标准差来自重叠窗口中的全部元素，所以与原始训练序列只统计一次得到的参数会略有区别。我们没有使用高污染加权损失，因此后面的高污染结论是对已有模型的评估。

资料依据：

- Final_Report.pdf, III-F, Eqs. (12)–(19).
- src/models/trained/lstm.py
- [5] https://doi.org/10.1162/neco.1997.9.8.1735
- [6] https://arxiv.org/abs/1412.6980

### 第 8 页：Validation selects smaller candidates

建议 50 秒

我们没有根据测试结果挑模型。树比较15叶和31叶，LSTM比较32和64个隐藏单元，按2013年验证MAE为每个预测距离分别选择。表里可以看到，最终四个距离都选中较小候选。但一小时处，32和64单元只差大约0.010微克每立方米，因此这个结果只支持本次候选选择，不能说明较小网络普遍更好。候选数量也很有限，这不是大规模调参实验。

资料依据：

- results/development/20261110T033132Z_a489ec4b/candidate_scores.csv
- results/development/20261110T155343Z_148b19a0/candidate_scores.csv

### 第 9 页：Evaluation at three levels

建议 55 秒

评价先看全部有效目标的MAE、RMSE和平均偏差，再把观测超过训练Q90和Q95的小时单独取出，计算条件误差。Q90是218，Q95是274，单位都是微克每立方米。它们是研究中的训练分位数，不是官方健康等级。分类精确率和召回率使用所有评分小时，条件回归只看真实高污染小时，这两个分母不同。事件分析再看连续超阈值过程。每个预测距离内部，六个模型使用相同目标，保证模型间比较一致。

资料依据：

- Final_Report.pdf, IV-B/C.
- results/final/20261110T155715Z/metrics.csv
- results/final/20261110T155715Z/episode_metrics.csv
- [4] https://doi.org/10.1016/j.ijforecast.2006.03.001

### 第 10 页：Overall MAE favors models fitted to Beijing

建议 55 秒

先看总体结果。LSTM在一小时和六小时的MAE最低，树模型在十二和二十四小时最低。二十四小时树的MAE是58.76，持续性基线是66.07，下降约11.1%。基础模型多数距离接近持续性基线，没有出现全面领先。日周期基线在短距离明显较差，因为昨天同时刻的浓度比不上当前浓度所包含的信息。这里的差异来自一次保存实验，我们没有计算统计显著性或置信区间。

资料依据：

- Final_Report.pdf, IV-D and Table V.
- results/final/20261110T155715Z/metrics.csv

### 第 11 页：The 24-hour ranking reverses during high pollution

建议 60 秒

这是我们的核心结果。同样是二十四小时预测，蓝色的总体MAE让树和LSTM看起来较好，但是橙色只看真实浓度超过218的小时，排名发生了变化。树的Q90 MAE是170.24，而持续性只有128.01。也就是说，树总体误差下降11.1%的同时，高浓度误差却增加约33%。因此，选择总体MAE最小的模型，并不能保证高污染时段也最可靠。我们不能仅凭这一现象确定是损失函数还是预训练导致的，因为没有相应消融实验。

资料依据：

- Final_Report.pdf, IV-E, Tables V/VII.
- results/final/20261110T155715Z/metrics.csv

### 第 12 页：Chronos-2 is competitive at intermediate horizons

建议 55 秒

高浓度结果也不是单一模型全部获胜。一小时LSTM最低，六小时和十二小时Chronos-2最低，二十四小时持续性最低，日周期基线与它相同。但是六小时Chronos-2是78.41，持续性是80.13，改善较小。没有重复种子和不确定性分析，我们将其表述为有竞争力，而不是已经证明优越。Q95这个更高阈值也出现长距离排名变化。四个距离的有效高浓度样本数略有不同，所以跨距离变化不能完全归结为预测距离本身。

资料依据：

- Final_Report.pdf, IV-E, Tables VII/VIII.
- results/final/20261110T155715Z/metrics.csv

### 第 13 页：A severe peak illustrates underprediction

建议 55 秒

这页展示保存评分范围内最大的观测峰值，2014年1月16日凌晨四点，浓度671。我们画的是六小时预测，在峰值前后各二十四小时。可以看到，模型对快速上升和峰值的幅度及时间都有不同程度的偏差。这个案例是按真实观测最大值事后选出来的，不是随机案例，也不代表一般性能。它只是帮助理解误差形态，模型优劣仍以完整表格为依据。为了图上可读，日周期基线没有放进这个案例曲线。

资料依据：

- Final_Report.pdf, Fig. 3 and IV-G.
- results/final/20261110T155715Z/test_predictions.csv
- The slide uses a narrower ±24 h window from the same saved predictions.

### 第 14 页：Episode detection weakens at 24 hours

建议 55 秒

事件以评分小时网格上连续超过阈值的时段定义，缺失和未覆盖小时都会中断事件。Q90一共有78个观测事件。六小时Chronos-2的CSI最高，为0.476，对应50次命中、28次漏报和27次误报。二十四小时持续性最高，为0.237，而LSTM只有约0.037。这里允许前后三小时的匹配容差，而且没有一对一事件匹配，所以这个CSI是本项目定义下的检测指标，不能直接等同于运营预警能力。

资料依据：

- Final_Report.pdf, IV-C/G.
- results/final/20261110T155715Z/episode_metrics.csv
- src/evaluation/episode_metrics.py

### 第 15 页：Advance warnings weaken for isolated episodes

建议 60 秒

为了区分事后检测和提前预警，我们要求预测在事件开始之前发出，并且预测目标位于事件内部，再汇总四个预测距离。整体事件上持续性平均提前6.92小时，看起来不错。但是只保留之前至少安静24小时的38个孤立事件后，它降到0.03小时。Chronos-2也从6.18降到0.89小时。均值包括没有提前预警时的零。这说明较多表面提前量可能来自相邻污染事件之间的高水平延续，当前结果不足以支持一个可靠的孤立事件启动预警系统。

资料依据：

- Final_Report.pdf, IV-G and Table XI.
- results/final/20261110T155715Z/episode_lead_times.csv
- src/evaluation/episode_metrics.py

### 第 16 页：Which results transfer to 12 Beijing stations?

建议 65 秒

我们把六个模型冻结后，用北京另外一套数据里的十二个站点做检验。各站只看自己的历史，沿用原训练集的高污染阈值。看二十四小时：LSTM 的总体平均误差是 53.64，比持续性的 55.38 小；但在高污染小时，误差却从持续性的 131.30 升到 171.72。逐站比较，十二站中有十一个站的 LSTM 出现这种反转，树模型有九个。换到六和十二小时，原来高污染误差最低的 Chronos-2 被持续性超过。可见，整体改善掩盖高污染误差的现象比具体模型排名更容易迁移。十二站同属北京，下一步应到另一座城市验证。

资料依据：

- Final_Report.pdf, IV-I; Table: External 24-hour MAE.
- results/external/uci501_2015_2016/tables/
- [17] https://doi.org/10.24432/C5RK5G

### 第 17 页：Conclusions

建议 40 秒

选模型要先说清楚用途。预测日常浓度，和预测高污染小时，可能选出不同的方法；二十四小时的跨站结果说明了这一点。六和十二小时的高污染赢家换了，但 Chronos-2 在外部六小时总体误差上仍然最低。最后，原站的事件分析说明，命中一次污染过程和提前预报它的开始是两个问题。谢谢。

资料依据：

- Final_Report.pdf, V-B.

### 第 18 页：Appendix A: LSTM gates and model settings

答辩备用，不计入正式时间

如果老师问LSTM具体怎样更新状态，可以按这组门控方程解释。输入门决定新信息写入，遗忘门控制旧状态保留，输出门控制读出，最后一个隐藏状态进入线性预测层。这里只用一层32单元，没有注意力或额外高污染损失。树模型是直方图梯度提升回归，不是LightGBM。

资料依据：

- Final_Report.pdf, III-E/F.
- src/models/trained/lstm.py
- src/models/trained/hist_gradient_boosting.py

### 第 19 页：Appendix B: Overall MAE and RMSE

答辩备用，不计入正式时间

这页提供总体MAE和RMSE的完整结果。RMSE更强调较大误差，因此某些距离的最优模型会与MAE不同。例如24小时LSTM的RMSE略低于树，而树的MAE更低。我们不会把单一指标的最优写成全面最优。

资料依据：

- Final_Report.pdf, Tables V/VI.
- results/final/20261110T155715Z/metrics.csv

### 第 20 页：Appendix C: Threshold classification and conditional bias

答辩备用，不计入正式时间

如果老师问平均偏差接近零是不是表示没有系统性低估，可以看这里。树的总体偏差只有正1.71，但Q90条件偏差是负165.86。不同浓度区域的误差可能相互抵消。分类表还显示精确率与召回率之间的权衡，低召回不能被较好精确率掩盖。

资料依据：

- Final_Report.pdf, IV-E/F and Table IX.
- results/final/20261110T155715Z/metrics.csv

### 第 21 页：Appendix D: Data, code and saved evidence

答辩备用，不计入正式时间

UCI 381 用于训练、选择和原站测试。UCI 501 只用于冻结模型的跨站评估。提交包的 03_Code 内有数据说明、模型、脚本和结果；无需加载基础模型权重即可重新计算外部误差表。

资料依据：

- Final_Report.pdf, IV-K.
- https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data
- results/final/20261110T155715Z/manifest.json

### 第 22 页：Appendix E: Contribution of each team member

答辩备用，不计入正式时间

姓名按第 21 组进度报告列出。学号和具体贡献由每位成员核实填写。

资料依据：

- Final_Report.pdf, VI.

### 第 23 页：References 1 / 2

答辩备用，不计入正式时间

论文共有十七条参考资料：十四篇研究文献、WHO 指南以及两个 UCI 数据集。

资料依据：

- [1] WHO https://who.int/publications/i/item/9789240034228
- [2] Liang et al. https://doi.org/10.1098/rspa.2015.0257
- [3] Chen https://doi.org/10.24432/C5JS49
- [4] Hyndman & Koehler https://doi.org/10.1016/j.ijforecast.2006.03.001
- [5] Hochreiter & Schmidhuber https://doi.org/10.1162/neco.1997.9.8.1735
- [6] Kingma & Ba https://arxiv.org/abs/1412.6980
- [7] Friedman https://doi.org/10.1214/aos/1013203451
- [8] Pedregosa et al. https://jmlr.org/papers/v12/pedregosa11a.html

### 第 24 页：References 2 / 2

答辩备用，不计入正式时间

新增的第十七条是 UCI 501，给出十二站的逐小时数据。两个数据集的用途与下载入口见第 21 页。

资料依据：

- [9] Vaswani et al. https://arxiv.org/abs/1706.03762
- [10] Nie et al. https://arxiv.org/abs/2211.14730
- [11] Lim et al. https://doi.org/10.1016/j.ijforecast.2021.03.012
- [12] Das et al. https://proceedings.mlr.press/v235/das24c.html
- [13] Ansari et al. https://arxiv.org/abs/2403.07815
- [14] Ansari et al. https://arxiv.org/abs/2510.15821
- [15] Woo et al. https://arxiv.org/abs/2402.02592
- [16] Tashman https://doi.org/10.1016/S0169-2070(00)00065-0

## 可能的教师提问

**1. 你们的贡献是什么？**

我们的贡献是重建并核验已有数据转换，统一六种模型的输入和评分流程，并分析整体误差与高污染、事件和提前预警之间的差异。我们没有提出新网络，也没有把计划中的加权损失说成完成的实验。

**2. 38 列处理后数据是否都进了模型？**

没有。正式输入只有 PM2.5 的连续 72 小时历史。树模型从它计算 18 个历史特征，其余序列模型直接读这段历史。审计确认从原表和处理后表提取目标会得到相同的正式窗口。

**3. 为什么没有填补缺失值？**

当前协议保留小时网格，仅接受历史完全有效的窗口。这样容易明确各模型可见的信息，但会降低覆盖率，所以结论仅适用于评分样本。因果填补应作为后续对照实验。

**4. 为什么 24 小时两个基线完全相同？**

持续性预测使用 y(t)，日周期基线使用 y(t+h−24)。当 h=24 时后者也等于 y(t)。这来自公式定义。

**5. 零样本是否说明基础模型从没看过北京数据？**

不能这样说。它仅说明本项目没有用北京标签更新预训练参数。预训练数据是否包含这份公开序列仍不确定。

**6. 整体 MAE 更低，为什么高污染时反而更差？**

总体平均混合了不同浓度区域。24 小时 HistGB 的总体 MAE 为 58.76，但真实 Q90 小时的 MAE 为 170.24，高于持续性的 128.01。该结果说明需要分层评估。我们没有消融证据把原因归结到某一种机制。

**7. 为什么 CSI 不能证明预警有效？**

事件检测允许前后三小时的容差，还没有一对一匹配。真正提前预警还要求在事件开始前发出预测。孤立事件的提前量明显更低，因此命中率本身不足以支持可靠预警。

**8. 是否能宣称 Chronos-2 显著更好？**

不能。它在部分距离有较低的保存误差，但当前没有置信区间或重复训练研究。我们使用“在部分距离有竞争力”的表述。

**9. 测试集是否完全没有被查看？**

不是。项目此前查看过 2014 年描述统计和较早结果，之后修正了 LSTM 标准化，重新训练和选择，才形成当前冻结结果。当前实验应称为修订后的记录评估。新的确认性实验需要预留未查看的时期。

**10. 如何复核结果？**

原始转换见 scripts/reconstruct_preprocessing.py。正式窗口、模型与评价分别在 src/data、src/models、src/evaluation 中。当前冻结结果目录为 results/final/20261110T155715Z/，包含预测、指标、事件与提前量以及输出哈希。

外部数据来源：[17] Song Chen, Beijing Multi-Site Air Quality, UCI (2017), https://doi.org/10.24432/C5RK5G。
