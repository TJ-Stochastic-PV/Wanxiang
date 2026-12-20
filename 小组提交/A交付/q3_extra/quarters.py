"""Evaluate the unchanged methods on four disjoint 32-day validation periods."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import candidate

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent.parent/'q3'))
import baseline as solution

def main():
    data = pd.read_csv(here.parent.parent/'q3/train.csv',parse_dates=['time'])
    rows=[]
    for end in pd.date_range('2025-03-31','2025-12-31',freq='QE'):
        cut=end-pd.Timedelta(days=31)
        train=data[data.time<cut]
        original=solution.fit(train.copy())
        model=candidate.fit(train.copy())
        for site,s in data[(data.time>=cut)&(data.time<end+pd.Timedelta(days=1))].groupby('site'):
            assert len(s)==3072 and s.capacity_mw.nunique()==1
            for i in range(4):
                block=s.iloc[768*i:768*(i+1)]
                h=block.iloc[:672].copy()
                f=block.iloc[672:,:5].copy()
                assert train.time.max()<h.time.min() and h.time.max()<f.time.min()
                y=block.power_mw.to_numpy()[-96:]
                base=solution.predict(original,h,f)
                uncalibrated=candidate.predict_no_history_calibration(model,h,f)
                np.testing.assert_allclose(uncalibrated,base,rtol=0,atol=1e-12)
                predictions={'SeasonalNaive':h.power_mw.to_numpy()[-96:],'original':base,
                             'uncalibrated':uncalibrated,'calibrated':candidate.predict(model,h,f)}
                item={'quarter':end.quarter,'train_end':train.time.max(),'site':site,'target':f.time.min()}
                for method,p in predictions.items():
                    assert p.shape==(96,) and np.isfinite(p).all()
                    item[method]=np.mean(np.abs(y-p))/float(f.capacity_mw.iloc[0])*100
                rows.append(item)
    scores=pd.DataFrame(rows)
    cols=list(predictions)
    assert len(scores)==48
    by_site=scores.groupby(['quarter','site'])[cols].mean()
    avg=by_site.groupby('quarter').mean()
    scores.to_csv(here/'samples.csv',index=False)
    by_site.to_csv(here/'sites.csv')
    avg.to_csv(here/'quarters.csv')
    print(avg.to_string(float_format=lambda x:f'{x:.6f}'))
    print('Improved cases:',int((scores.calibrated<scores.original).sum()),'of',len(scores))
    print('Mean over 48 equally weighted cases:',scores[cols].mean().round(6).to_dict())
if __name__=='__main__':
    main()
