"""Recalculate all primary metrics from point forecasts and the original timestamps."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
methods=['AutoRidge','SeasonalNaive']
src=pd.read_csv(ROOT.parents[1]/'packages/energy-expert/dataset/PVOD/station00.csv',parse_dates=['date_time'])
s=src.sort_values('date_time').drop_duplicates('date_time').set_index('date_time').power
gaps=s.index.to_series().diff()>pd.Timedelta(minutes=15)
s=s.loc[gaps[gaps].index[-1]:]
assert len(src)==28896 and len(s)==15802 and gaps.sum()==2
assert s.index.equals(pd.date_range(s.index[0],periods=len(s),freq='15min'))
cfg=json.loads((RAW/'selection.json').read_text())
a=int(len(s)*.6)
b=a+int(len(s)*.2)
assert cfg['inner_n_windows']==(a-672)//96
rows=[]
for phase,lo,hi in [('validation',a,b),('test',b,len(s))]:
    assert pd.Timestamp(cfg['boundaries'][phase+'_start'])==s.index[lo]
    assert pd.Timestamp(cfg['boundaries'][phase+'_end'])==s.index[hi-1]
    want=(hi-lo)//96*96
    score=pd.read_csv(RAW/('validation_scores.csv' if phase=='validation' else 'test_comparison_scores.csv')).set_index('model')
    print(phase,lo,hi,hi-lo,'scored',want,'omitted',hi-lo-want)
    for name in methods:
        path=RAW/(f'validation_{name}.csv' if phase=='validation' else 'test_comparison_forecasts.csv')
        df=pd.read_csv(path,parse_dates=['ds','origin'])
        df=df[df.model==name].sort_values('ds')
        assert len(df)==want and df.unique_id.eq('PVOD').all()
        assert pd.DatetimeIndex(df.ds).equals(s.index[lo:lo+want])
        assert np.array_equal(df.lead,np.tile(np.arange(1,97),want//96))
        assert (df.ds-df.origin==pd.to_timedelta(df.lead*15,unit='min')).all()
        np.testing.assert_allclose(df.y,s.loc[df.ds],rtol=0,atol=1e-10)
        if name=='SeasonalNaive':
            np.testing.assert_allclose(df.y_pred,s.loc[df.ds-pd.Timedelta(days=1)],atol=1e-10)
        err=df.y_pred-df.y
        assert np.isfinite(err).all()
        mae=err.abs().mean()
        rmse=np.sqrt((err**2).mean())
        np.testing.assert_allclose([mae,rmse],score.loc[name,['mae','rmse']].astype(float),rtol=0,atol=1e-10)
        rows.append(dict(split=phase,model=name,n=want,mae=mae,rmse=rmse))
scores=pd.DataFrame(rows)
scores['rank']=scores.groupby('split').mae.rank().astype(int)
scores.sort_values(['split','rank']).to_csv(ROOT/'metrics.csv',index=False)
assert list(scores[scores.split=='validation'].sort_values('rank').model)==cfg['selected_models']
test=pd.read_csv(RAW/'test_comparison_forecasts.csv',parse_dates=['ds','origin'])
wide=test[test.model.isin(methods)].pivot(index=['origin','ds','y'],columns='model',values='y_pred').reset_index()
assert len(wide)==3072 and not wide.isna().any().any()
window=wide[methods].sub(wide.y,axis=0).abs().groupby(wide.origin).mean()
window.to_csv(ROOT/'window_mae.csv')
print(scores.to_string(index=False))
print('AutoRidge wins:',sum(window.AutoRidge<window.SeasonalNaive),'/',len(window))
z=wide.iloc[:96]
z.to_csv(ROOT/'first_window.csv',index=False)
print(z.iloc[47].to_string())
fonts=['Microsoft YaHei','SimHei','Noto Sans CJK SC','WenQuanYi Zen Hei','PingFang SC']
font=next((n for n in fonts if n in {f.name for f in fontManager.ttflist}),None)
if font: mpl.rcParams['font.sans-serif']=[font,'DejaVu Sans']
mpl.rcParams.update({'axes.unicode_minus':False,'font.size':12})
fig,ax=plt.subplots(figsize=(10,4.15),layout='constrained')
x=np.arange(96)
for key,color,style,label,lw in [('y','#172635','-',('实测功率' if font else 'Observed'),2.1),
 ('SeasonalNaive','#C0651A','--','SeasonalNaive',1.85),('AutoRidge','#126BA3','-','AutoRidge',1.65)]:
    ax.plot(x,z[key],color=color,lw=lw,linestyle=style,label=label)
ax.set_xticks([0,13,25,37,47,61,73,85,95],[t.strftime('%H:%M') for t in z.ds.iloc[[0,13,25,37,47,61,73,85,95]]])
ax.set_xlim(0,95)
ax.set_ylim(-.1,max(z[['y',*methods]].max())*1.12)
ax.axvline(25,color='#a8b4bc',lw=.9,ls=':')
ax.set_ylabel('功率（原始单位）' if font else 'Power (source units)')
ax.set_xlabel('时间（5月11日17:45至5月12日17:30）' if font else 'Time (May 11, 17:45 to May 12, 17:30)')
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=3,frameon=False)
ax.grid(axis='y',color='#d8dfe4',lw=.7)
ax.spines[['top','right']].set_visible(False)
fig.savefig(ROOT/'first_window.png',dpi=240)
plt.close(fig)
