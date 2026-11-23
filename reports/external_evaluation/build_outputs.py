"""Presentation-only charts and text from the verified external tables."""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'results/external/uci501_2015_2016'
DEST=ROOT/'reports/external_evaluation'
OUTPUT=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else DEST/'generated'
LABELS={'persistence':'Persistence','seasonal_naive':'Seasonal naive','hist_gradient_boosting':'HistGB','lstm_mse':'LSTM','timesfm_2p5':'TimesFM 2.5','chronos_2':'Chronos-2'}
COLORS=['#666666','#999999','#277da8','#d27033','#86549c','#28836a']

def mdtable(frame):
    rows=[list(frame.columns)]+frame.astype(str).values.tolist()
    return '\n'.join(['| '+' | '.join(rows[0])+' |','|'+'|'.join(['---']*len(rows[0]))+'|']+['| '+' | '.join(r)+' |' for r in rows[1:]]).replace(chr(92)+'n',chr(10))

def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    findings=json.loads((RUN/'findings.json').read_text())
    macro=pd.read_csv(RUN/'tables/macro_metrics.csv',dtype={'period':str})
    m=macro.loc[macro.period.eq('2015-2016')]
    wide=pd.read_csv(RUN/'tables/ranking_reversal.csv',dtype={'period':str})
    w=wide.loc[wide.period.eq('2015-2016') & wide.horizon.eq(24)]
    cov=pd.read_csv(RUN/'tables/coverage.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,scope,title in zip(axes,['overall','Q90','Q95'],['All scored hours','Observed PM2.5 > 218','Observed PM2.5 > 274']):
        for (model,label),color in zip(LABELS.items(),COLORS):
            sub=m.loc[m.model.eq(model)&m.scope.eq(scope)].sort_values('horizon')
            ax.plot(sub.horizon,sub.mae,'o-',color=color,label=label,linewidth=1.5,markersize=4)
        ax.set_title(title,fontsize=11);ax.set_xlabel('Forecast horizon (hours)');ax.set_xticks([1,6,12,24]);ax.grid(alpha=.18)
    axes[0].set_ylabel('Station-macro MAE (µg/m³)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=6,frameon=False,fontsize=9)
    fig.savefig(OUTPUT/'external_macro_mae.png',dpi=240);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,5.6),layout='constrained')
    station_ids={s:i+1 for i,s in enumerate(sorted(w.station.unique()))}
    for ax,model,color in zip(axes,['hist_gradient_boosting','lstm_mse'],[COLORS[2],COLORS[3]]):
        sub=w.loc[w.model.eq(model)]
        ax.axhline(0,color='#888888',lw=.8);ax.axvline(0,color='#888888',lw=.8)
        ax.scatter(sub.overall,sub.Q90,c=color,s=34,zorder=3)
        for row in sub.itertuples():
            sid=station_ids[row.station]
            ax.annotate(str(sid),(row.overall,row.Q90),xytext=(4,5 if sid%2 else -9),textcoords='offset points',fontsize=8)
        ax.set_title(f'{LABELS[model]}: {int(sub.reversal_Q90.sum())}/12 stations reverse')
        ax.set_xlabel('Overall MAE improvement vs persistence (%)')
        ax.set_ylabel('Q90 MAE improvement vs persistence (%)');ax.grid(alpha=.18);ax.margins(.25)
    fig.suptitle('24-hour forecasts | positive = lower error than persistence',fontsize=12)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([],[],linestyle='none') for _ in station_ids],
        [f'{i}  {s}' for s,i in station_ids.items()],loc='outside lower center',ncol=4,frameon=False,fontsize=8,handlelength=0)
    fig.savefig(OUTPUT/'external_station_reversal.png',dpi=240);plt.close(fig)
    h24=m.loc[m.horizon.eq(24)].pivot(index='model',columns='scope',values='mae').reindex(LABELS)
    h24['Overall improvement (%)']=100*(1-h24.overall/h24.loc['persistence','overall'])
    h24['Q90 change (%)']=100*(h24.Q90/h24.loc['persistence','Q90']-1)
    h24=h24[['overall','Q90','Q95','Overall improvement (%)','Q90 change (%)']]
    h24.index=[LABELS[i] for i in h24.index];h24.index.name='Model'
    h24.to_csv(OUTPUT/'24h_summary.csv');display=h24.round(2).reset_index()
    winners=[]
    for (scope,h),g in m.groupby(['scope','horizon']):
        winner=g.loc[g.mae.idxmin()]
        tied=g.loc[np.isclose(g.mae,winner.mae,rtol=0,atol=1e-9),'model']
        winners.append({'scope':scope,'horizon':int(h),'winner':' / '.join(LABELS[x] for x in tied),'mae':float(winner.mae)})
    counts=findings['h24_reversal_counts']
    w.to_csv(OUTPUT/'24h_station_results.csv',index=False)
    mincov=float(cov.coverage_fraction.min()*100);maxcov=float(cov.coverage_fraction.max()*100)
    peryear=macro.loc[macro.horizon.eq(24)&macro.scope.isin(['overall','Q90'])].pivot(index=['period','model'],columns='scope',values='mae').reset_index()
    peryear['model']=peryear.model.map(LABELS);peryear.round(3).to_csv(OUTPUT/'24h_by_year.csv',index=False)
    text=f'''# 北京多站点外部验证结果

本次实验固定原六模型，在 UCI 501 全部 12 个站点的 2015–2016 年数据上完成外部测试。未重新训练、调参或重新拟合标准化参数。

### 实验规模与口径

- 24 个站点年份组合、4 个预测时距，共 {findings['scored_pairs_per_model']:,} 个有效站点—起点—时距配对／模型。
- 六模型合计保存 {findings['total_saved_predictions']:,} 条预测，144 个预测文件；六模型使用相同评分样本。
- 过去 72 小时 PM2.5 预测未来 1、6、12、24 小时；各站点、各年份独立建窗。
- Q90=218、Q95=274 μg/m³ 均来自原数据集 2010–2012 年训练集。这两个名称不表示新站点恰有 10%／5% 的小时超过阈值。
- 主表先合并每站点的两年样本计算指标，再对 12 站等权平均。逐年结果另存。
- 站点年份时距的评分覆盖率为 {mincov:.1f}%–{maxcov:.1f}%（分母为全年小时数，包含建窗及预测边界损失）。

### 24 小时预测结果

MAE 单位为 μg/m³；Overall improvement 正值表示优于 persistence；Q90 change 正值表示高污染误差更高。

{mdtable(display)}

HistGB 在 {counts['hist_gradient_boosting']['reversal_Q90']}/12 个站点同时满足“总体 MAE 更低、Q90 MAE 更高”；LSTM 为 {counts['lstm_mse']['reversal_Q90']}/12。Q95 下对应为 {counts['hist_gradient_boosting']['reversal_Q95']}/12 和 {counts['lstm_mse']['reversal_Q95']}/12。统计口径为每站点合并两年后的结果。

### 对原结论的影响

排名反转在新站点上重复出现，增强了原研究的实证依据。同时，HistGB 相对 persistence 的总体 MAE 优势由原 2014 评估的约 11.1% 缩小到本次的 1.35%；2016 年单独汇总时，HistGB 的总体 MAE 反而更高。这说明源站点训练得到的整体优势具有迁移边界。

原数据中 Chronos-2 在 6、12 小时 Q90 误差上的领先没有在本次多站点汇总中延续：这两个时距的 Q90 和 Q95 均由 persistence 取得最低 MAE。Chronos-2 在本次 6 小时总体 MAE 上最低。论文应把“基础模型的优势依赖站点、年份和评价目标”作为结果讨论的一部分。

![各预测时距的站点等权 MAE](external_macro_mae.png)

![逐站点排名反转](external_station_reversal.png)

### 各评价条件下的最佳模型

{mdtable(pd.DataFrame(winners).round(3))}

### 研究结论的边界

本实验评估冻结模型的北京地区跨站点、跨时期迁移。12 个站点共享区域污染过程，不能当作 12 次独立重复。原 LSTM 和 HistGB 仅在源站点训练，本实验没有比较每个新站点重新训练后的上限。

完整历史窗口规则排除了缺测附近的许多时段，结论适用于保留样本。基础模型预训练是否覆盖这些公开数据仍未知。原 2014 测试暴露的历史保留；本次新增外部测试独立登记规则和模型状态。

事件指标沿用原实现，匹配容差 ±3 小时，允许非一对一匹配。预警分析中的 isolated 指两次评分网格事件间隔至少 24 小时，间隔可能包含无法评分的小时，不能直接解释为完整观测的平静期。

### 复现与核验

外部实验入口在 scripts/external_evaluation/；冻结协议、源文件／权重校验值、运行记录、全部预测和指标位于 results/external/uci501_2015_2016/。

TimesFM 默认逐条 GPU 推理，本次改为 batch=256，四个时距仍分别调用。在原 2013 验证集 256 个预测上，最大数值差为 0.00042725 μg/m³，阈值判定一致。完整对照和变更记录随结果保存。

来源：UCI Machine Learning Repository, Beijing Multi-Site Air Quality，dataset 501。下载地址和压缩包 SHA-256 已记录。仅使用嵌套 PRSA2017 压缩包内的 12 个原始站点 CSV。
'''
    (OUTPUT/'外部验证结果说明.md').write_text(text,encoding='utf-8')
    insertion=f'''External evaluation across stations and later years

We evaluated the six frozen models on all 12 stations in the UCI Beijing Multi-Site Air Quality dataset (dataset 501), restricting target years to 2015 and 2016. Each station used its own 72-hour PM2.5 history and the original 1-, 6-, 12- and 24-hour horizons. No model, hyperparameter or scaler was fitted on these data. Each station-year formed a separate window partition. The source-training thresholds, 218 and 274 micrograms per cubic metre, were retained. The protocol and artifact hashes were recorded before external inference; an inference batching amendment was verified on the original 2013 validation partition.

The evaluation retained {findings['scored_pairs_per_model']:,} station-origin-horizon pairs per model. We computed metrics over both years within each station, then averaged the 12 station metrics equally. At 24 hours, persistence, HistGB and LSTM achieved overall MAE values of {h24.loc['Persistence','overall']:.2f}, {h24.loc['HistGB','overall']:.2f} and {h24.loc['LSTM','overall']:.2f}, respectively. Their Q90-conditioned MAEs were {h24.loc['Persistence','Q90']:.2f}, {h24.loc['HistGB','Q90']:.2f} and {h24.loc['LSTM','Q90']:.2f}. HistGB reduced overall MAE while increasing Q90 MAE in {counts['hist_gradient_boosting']['reversal_Q90']} of 12 stations; LSTM showed this reversal in {counts['lstm_mse']['reversal_Q90']} stations. Full station-year and Q95 results accompany the study.

Coverage ranged from {mincov:.1f}% to {maxcov:.1f}% of annual hours across station-year-horizon groups under the complete-context rule. The stations share regional pollution episodes and are not independent replications. This tests frozen source-trained models rather than destination-specific refitting. Foundation-model pretraining overlap remains unknown. The external evaluation strengthens regional evidence without removing the documented history of the original 2014 test.
'''
    (OUTPUT/'Paper_Section_EN.txt').write_text(insertion,encoding='utf-8')
    for name in ['external_macro_mae.png','external_station_reversal.png','外部验证结果说明.md','Paper_Section_EN.txt']:
        shutil.copy2(OUTPUT/name,DEST/name)
    data={'findings':findings,'winners':winners,'h24':display.to_dict('records'),'coverage_pct':[mincov,maxcov],'insertion':insertion}
    (OUTPUT/'report_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(OUTPUT)

if __name__=='__main__':main()
