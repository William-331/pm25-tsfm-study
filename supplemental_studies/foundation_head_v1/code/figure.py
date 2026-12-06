from pathlib import Path
import os,pandas as pd
O=Path(os.environ.get('PM25_RUN',str(Path(__file__).resolve().parent/'run')))
MODELS=['timesfm','chronos2']
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mac=pd.read_csv(O/'tables/macro_metrics.csv');c=pd.read_csv(O/'tables/paired_comparison.csv');w=c.loc[c.horizon.eq(24)];fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),layout='constrained');sels=[('overall','All eligible hours'),('Q90','Observed PM2.5 > 218')];labels={'timesfm':'TimesFM 2.5','chronos2':'Chronos-2'}
for ax,(scope,title) in zip(axes,sels):
 v=w[w.dataset.eq('external')&w.scope.eq(scope)].set_index('model');yd=[1,0];lims=[*v.zero_mae,*v.tuned_mae,v.persistence_mae.iloc[0]];pad=max(lims)-min(lims);ax.set_xlim(min(lims)-.22*pad,max(lims)+.25*pad);ax.set_ylim(-.65,1.65);ax.axvline(v.persistence_mae.iloc[0],color='#64748b',ls='--',lw=1.3);ax.set_yticks(yd,[labels[k] for k in MODELS]);ax.set_title(title,loc='left',fontsize=12,fontweight='bold');ax.set_xlabel('MAE (µg/m³), lower is better');ax.grid(axis='x',alpha=.15);ax.spines[['top','right','left']].set_visible(False)
 for yi,k in zip(yd,MODELS):
  f=v.loc[k];ax.plot([f.zero_mae,f.tuned_mae],[yi,yi],color='#9aa8b4',lw=2);ax.scatter(f.zero_mae,yi,facecolor='white',edgecolor='#0c6d74',s=65,zorder=3);ax.scatter(f.tuned_mae,yi,color='#0c6d74',s=65,zorder=4);ax.text(f.zero_mae,yi+.15,f'{f.zero_mae:.2f}',ha='center',fontsize=9);ax.text(f.tuned_mae,yi-.25,f'{f.tuned_mae:.2f}',ha='center',fontsize=9)
fig.suptitle('24-hour forecasts at 12 Beijing stations, 2015–2016',fontsize=14,fontweight='bold');fig.legend(handles=[Line2D([],[],marker='o',color='#0c6d74',markerfacecolor='white',ls='',label='Zero-shot'),Line2D([],[],marker='o',color='#0c6d74',ls='',label='Fine-tuned'),Line2D([],[],color='#64748b',ls='--',label='Persistence')],loc='outside lower center',ncol=3,frameon=False);fig.savefig(O/'external_24h.png',dpi=165);plt.close(fig)
