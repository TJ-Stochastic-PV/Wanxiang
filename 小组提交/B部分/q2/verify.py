"""Validate the regenerated forecasts, reported scores and shared case keys."""
from pathlib import Path
import pandas as pd
import numpy as np

out=Path(__file__).resolve().parent
root=out.parent
q3=root/'q3'
raw=root.parent/'A交付'/'q1'/'raw'
def equal(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
for split in ['validation','test']:
    b=pd.read_csv(out/(split+'.csv'))
    for m in ['SeasonalNaive','AutoRidge']:
        f='validation_'+m+'.csv' if split=='validation' else 'test_comparison_forecasts.csv'
        a=pd.read_csv(raw/f)
        a=a[a.model==m].sort_values('ds').reset_index(drop=True)
        assert a[['origin','ds','lead']].equals(b[['origin','ds','lead']])
        equal(a.y,b.y)
        equal(a.y_pred,b[m])
        print(split,m,len(a),'max delta',abs(a.y_pred-b[m]).max())
    if split=='validation': val=b
for r in pd.read_csv(out/'scores.csv').itertuples():
    g={'validation':val,'test':b}.get(r.group,b[(b.scene==r.group)|(b.half==r.group)])
    assert len(g)==r.points and g.origin.nunique()==r.windows
    err=g[r.method]-g.y
    equal([r.MAE,r.RMSE,r.bias,r.maxAE],[err.abs().mean(),np.sqrt((err**2).mean()),err.mean(),err.abs().max()])
w=pd.read_csv(out/'windows.csv')
rows=[]
for name,d in w.groupby('scene'):
    assert len(d)==16
    diff=d.Mean7-d.SeasonalNaive
    loo=(diff.sum()-diff)/(len(diff)-1)
    rows.append([name,len(d),diff.lt(0).sum(),diff.mean(),loo.min(),loo.max()])
check=pd.DataFrame(rows,columns=['scene','n','Mean7_beats_previous','mean_difference','loo_min','loo_max'])
check.to_csv(out/'sensitivity.csv',index=False)
print(check.to_string(index=False))
c=pd.read_csv(out/'case.csv')
assert c.origin.nunique()==1 and w.loc[w.average.idxmax(),'origin']==c.origin.iloc[0]=='2019-06-04 17:30:00'
assert c.loc[c.joint.idxmax(),'ds']=='2019-06-05 01:45:00'
x=pd.read_csv(q3/'points.csv')
z=pd.read_csv(q3/'summary.csv',index_col=0)
for m in ['naive','base','h1','h3','h7']:
    loss=(x[m]-x.truth).abs()/x.capacity_mw*100
    by_site=loss.groupby([x.quarter,x.site]).mean()
    equal(by_site.groupby(level=0).mean(),z[m].iloc[:4])
    equal(by_site.mean(),z[m].iloc[-1])
equal(z.loc['4',['naive','base']].round(4),[2.4727,1.8383])
assert len(x)==4608 and x.groupby(['quarter','site','date']).size().eq(96).all()
print('PASS: shared forecasts, four-method scores, sensitivity and ablations.')
