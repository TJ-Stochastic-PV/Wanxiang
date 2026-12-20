"""Compare four methods on shared forecast windows."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
out=Path(__file__).resolve().parent
q=out.parent/'第一题'
raw=q/'raw'
s=pd.read_csv(q.parents[1]/'packages/energy-expert/dataset/PVOD/station00.csv',parse_dates=['date_time']).sort_values('date_time').drop_duplicates('date_time').set_index('date_time')
s=s.loc[s.index.to_series().diff().gt(pd.Timedelta(minutes=15)).loc[lambda x:x].index[-1]:]
assert len(s)==15802 and s.index.is_unique
models=['SeasonalNaive','AutoRidge','Median7','Mean7']
def read(f):
    return pd.read_csv(raw/f,parse_dates=['ds','origin'])
def build(phase):
    df=pd.concat([read('validation_'+m+'.csv') for m in models[:2]]) if phase=='validation' else read('test_comparison_forecasts.csv')
    a=df[df.model.isin(models[:2])].pivot(index=['origin','lead','ds','y'],columns='model',values='y_pred').reset_index()
    assert len(a)==3072 and a.origin.nunique()==32 and a.ds.is_unique
    assert (a.ds==a.origin+pd.to_timedelta(a.lead*15,unit='min')).all()
    assert np.array_equal(a.lead,np.tile(np.arange(1,97),32))
    np.testing.assert_allclose(a.y,s.loc[a.ds].power)
    assert (a.ds-pd.Timedelta(days=1)<=a.origin).all()
    past=np.stack([s.loc[a.ds-pd.Timedelta(days=j)].power for j in range(1,8)])
    np.testing.assert_allclose(a.SeasonalNaive,past[0],atol=1e-10)
    a['Median7']=np.median(past,axis=0)
    a['Mean7']=past.mean(axis=0)
    for name,j in [('ghi',0),('previous',1)]:
        a[name]=s.loc[a.ds-pd.Timedelta(days=j)].lmd_totalirrad.to_numpy()
    assert np.isfinite(a[models+['ghi','previous']]).all().all()
    a['D']=(a.ghi-a.previous).abs().groupby(a.origin).transform('mean')
    a['phase']=phase
    a['half']=np.where(a.lead<=48,'early','late')
    for m in models: a[m+'_ae']=(a[m]-a.y).abs()
    return a
v,t=map(build,['validation','test'])
cut=v.drop_duplicates('origin').D.median()
print('cut',cut)
for a in (v,t):
    a['scene']=np.where(a.D<=cut,'similar','changed')
    a.to_csv(out/(a.phase.iloc[0]+'.csv'),index=False)
ae=[m+'_ae' for m in models]
w=t.groupby('origin')[ae].mean()
w.columns=models
w['average']=w.mean(axis=1)
w=w.join(t.groupby('origin')[['D','scene']].first())
w.to_csv(out/'windows.csv')
rows=[]
for key,g in [('validation',v),('test',t),*t.groupby('scene'),*t.groupby('half')]:
    for m in models:
        e=g[m]-g.y
        rows.append([key,m,g.origin.nunique(),len(g),e.abs().mean(),np.sqrt((e**2).mean()),e.mean(),e.abs().max()])
table=pd.DataFrame(rows,columns=['group','method','windows','points','MAE','RMSE','bias','maxAE'])
table.to_csv(out/'scores.csv',index=False)
print(table.round(6).to_string(index=False))
print(pd.crosstab(w.scene,w[models].idxmin(axis=1)))
print(w.groupby('scene').D.agg(['min','max']))
o=w.average.idxmax()
c=t[t.origin==o].copy()
c['joint']=c[ae].mean(axis=1)
c.to_csv(out/'case.csv',index=False)
print(o,w.loc[o],c.nlargest(3,'joint')[['ds','y',*models,'ghi','previous','joint']].to_string(index=False))
print('peak hour',c.set_index('ds').joint.rolling(4).mean().idxmax())
print(c.loc[c.joint>2,['ds','y','ghi','previous']].round(3))
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':11,'axes.edgecolor':'#9CAEB9'})
colors=['#D26B35','#2264AF','#008875','#9465AB']
def save(fig,name):
    fig.tight_layout()
    fig.savefig(out/(name+'.png'),dpi=210,bbox_inches='tight')
    plt.close(fig)
fig,ax=plt.subplots(figsize=(10,3.65))
for key,col,label in [('similar','#007F78','相近日'),('changed','#CB602E','变化日')]:
    b=w[w.scene==key]
    ax.scatter(b.D,b.average,c=col,s=44,label=label)
ax.axvline(cut,color='#455B74',ls='--',label='验证集中位数 %.2f'%cut)
ax.set(xlabel='相邻两日同刻总辐照度的平均绝对差 D（原单位）',ylabel='四种方法的平均 MAE')
ax.legend(frameon=False,loc='upper left')
save(fig,'weather')
fig,axes=plt.subplots(2,1,figsize=(11,5.6),sharex=True,gridspec_kw={'height_ratios':[1.6,1]})
for name,col,ls in zip(['y']+models,['#13283E']+colors,['-','--','-','-.',':']):
    axes[0].plot(c.ds,c[name],color=col,label='实测功率' if name=='y' else name,lw=2.2 if name=='y' else 1.65,ls=ls)
for name,col,label in [('ghi','#13283E','当日实测'),('previous',colors[0],'前日同刻实测')]:
    axes[1].plot(c.ds,c[name],color=col,label=label,lw=1.8)
for ax,y in zip(axes,['功率（原单位）','总辐照度（原单位）']):
    ax.legend(ncol=5,frameon=False,fontsize=10,loc='lower center',bbox_to_anchor=(.5,1))
    ax.grid(axis='y',alpha=.22)
    ax.set_ylabel(y)
    ax.margins(x=.01)
axes[1].xaxis.set_major_locator(md.HourLocator(byhour=range(0,24,3)))
axes[1].xaxis.set_major_formatter(md.DateFormatter('%m-%d\n%H:%M'))
save(fig,'case')
