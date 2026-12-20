"""All 30 possible 96-day blocks in the last 125 days; each has 12 disjoint cases/site."""
import numpy as np
import pandas as pd
from pathlib import Path
import baseline
import previous
import solution


def main():
    data = pd.read_csv('train.csv', parse_dates=['time']).sort_values(['site', 'time'])
    train = data[data.time.dt.dayofyear <= 240]
    algorithms = {'ridge': baseline, 'previous': previous, 'full': solution}
    models = {name: alg.fit(train) for name, alg in algorithms.items()}
    rows = []
    for site, frame in data.groupby('site'):
        for day in range(247, 365):
            start = day * 96
            history = frame.iloc[start - 672:start]
            target = frame.iloc[start:start + 96]
            row = dict(site=site, day=day, date=target.time.iloc[0].date())
            for name, alg in algorithms.items():
                pred = alg.predict(models[name], history, target.iloc[:, :5])
                row[name] = np.abs(pred - target.power_mw.to_numpy()).mean() * 100 / target.capacity_mw.iloc[0]
            rows.append(row)
    daily = pd.DataFrame(rows)
    output = Path('results')
    output.mkdir(exist_ok=True)
    daily.to_csv(output / 'fixed_model_days.csv', index=False)
    windows = []
    for offset in range(30):
        cases = daily[daily.day.isin(range(247 + offset, 336 + offset, 8))]
        assert cases.groupby('site').size().eq(12).all()
        scores = cases.groupby('site')[list(algorithms)].mean().mean()
        windows.append(dict(offset=offset, first=cases.date.min(), last=cases.date.max(), **scores))
    result = pd.DataFrame(windows)
    result.to_csv(output / 'windows.csv', index=False)
    print(result[list(algorithms)].agg(['mean','median','min','max']).round(5))
    print('Wins against previous and ridge:', (result.full < result.previous).sum(),
          (result.full < result.ridge).sum())
    print('Unique site-days:', len(daily))
    print(daily[list(algorithms)].mean())


if __name__ == '__main__':
    main()
