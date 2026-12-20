"""Paired lookback ablation with fixed shrinkage."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
sys.dont_write_bytecode=True
student=Path(__file__).resolve().parent
import baseline as solution, candidate
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as md
out=Path(__file__).resolve().parent
data=pd.read_csv(student/'train.csv',parse_dates=['time'])
rows=[]
methods=['naive','base','h1','h3','h7']
for month in [3,6,9,12]:
    end=pd.Timestamp(2025,month,1)+pd.offsets.MonthBegin()
    cut=end-pd.Timedelta(days=32)
    train=data[data.time<cut]
    a=solution.fit(train.copy())
    b=candidate.fit(train.copy())
    for site,g in data[(data.time>=cut)&(data.time<end)].groupby('site'):
        assert len(g)==3072 and g.capacity_mw.nunique()==1
        assert g.time.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all()
        for i in range(4):
            block=g.iloc[768*i:768*(i+1)]
            h=block.iloc[:672].copy()
            f=block.iloc[672:,:5].copy()
            assert train.time.max()<h.time.min() and h.time.max()<f.time.min()
            r=f[['time','site','capacity_mw']].copy()
            r['quarter']=month//3
            r['date']=f.time.dt.normalize()
            r['truth']=block.power_mw.to_numpy()[-96:]
            r['naive']=h.power_mw.to_numpy()[-96:]
            r['base']=solution.predict(a,h,f)
            np.testing.assert_allclose(r.base,candidate.predict_no_history_calibration(b,h,f),rtol=0,atol=1e-12)
            for k in [1,3,7]:
                p=candidate.predict(b,h.tail(k*96),f)
                assert p.shape==(96,) and np.isfinite(p).all()
                r['h'+str(k)]=p
            rows.append(r)
x=pd.concat(rows,ignore_index=True)
assert len(x)==4608 and not x.duplicated(['site','time']).any()
x.to_csv(out/'points.csv',index=False)
err=x[methods].sub(x.truth,axis=0).abs().div(x.capacity_mw,axis=0)*100
d=err.groupby([x.quarter,x.site,x.date]).mean()
d['delta']=d.h7-d.base
d.to_csv(out/'days.csv')
s=d.groupby(level=[0,1]).mean()
s.to_csv(out/'sites.csv')
q=s.groupby(level=0).mean()
q.loc['mean']=q.mean()
q.to_csv(out/'summary.csv')
print(q.round(5),s.loc[4].round(5),sep='\n')
print('wins',d.delta.lt(0).groupby(level=0).sum())
site,date=d.loc[4].delta.idxmax()
print('worst',site,date,d.loc[(4,site,date)])
c=x[(x.site==site)&(x.date==date)]
c.to_csv(out/'failure.csv',index=False)
print(c.iloc[np.argmax((c.h7-c.truth).abs().values-(c.base-c.truth).abs().values)])
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':11})
fig,axes=plt.subplots(2,1,figsize=(10,4.6),sharex=True,gridspec_kw={'height_ratios':[2,1]})
for m,label,col,ls in [('truth','实测','#172D40','-'),('base','无校准','#1860A6','--'),('h7','7 天校准','#DB692F','-.')]:
    axes[0].plot(c.time,c[m],color=col,label=label,ls=ls,lw=1.9)
axes[0].legend(ncol=3,frameon=False)
axes[0].set_ylabel('功率（MW）')
delta=((c.h7-c.truth).abs()-(c.base-c.truth).abs())/c.capacity_mw*100
axes[1].bar(c.time,delta,width=.009,color=np.where(delta>0,'#DB692F','#008675'))
axes[1].set_ylabel('误差增量\n（百分点）')
axes[1].xaxis.set_major_formatter(md.DateFormatter('%H:%M'))
for ax in axes: ax.grid(axis='y',alpha=.2)
fig.tight_layout()
fig.savefig(out/'failure.png',dpi=210,bbox_inches='tight')


def equal(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
q3=out
x=pd.read_csv(q3/'points.csv')
z=pd.read_csv(q3/'summary.csv',index_col=0)
for m in ['naive','base','h1','h3','h7']:
    loss=(x[m]-x.truth).abs()/x.capacity_mw*100
    by_site=loss.groupby([x.quarter,x.site]).mean()
    equal(by_site.groupby(level=0).mean(),z[m].iloc[:4])
    equal(by_site.mean(),z[m].iloc[-1])
equal(z.loc['4',['naive','base']].round(4),[2.4727,1.8383])
assert len(x)==4608 and x.groupby(['quarter','site','date']).size().eq(96).all()
print('PASS: quarterly ablations.')
