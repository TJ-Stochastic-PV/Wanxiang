"""Reproduce all comparisons from the supplied data, with a frozen model per fold."""
from pathlib import Path
import numpy as np
import pandas as pd
import previous
import baseline
import solution

OUTPUT = Path('results')
FOLDS = {
    'early': (60, range(60, 120)),
    'dev1': (120, range(120, 180)),
    'dev2': (180, range(180, 240)),
    'holdout': (240, range(240, 333)),
    'winter': (333, [i for i in range(333, 365) if i not in range(340, 365, 8)]),
    'public': (333, range(340, 365, 8)),
}


def evaluate(data, fold, cutoff, days):
    train = data[data.time.dt.dayofyear <= cutoff]
    models = solution.fit(train)
    ridge = baseline.fit(train)
    old = previous.fit(train)
    lower = solution.fit_model(train, 0.180)
    upper = solution.fit_model(train, 0.190)
    for site, frame in data.groupby('site'):
        for day in days:
            start = day * 96
            history = frame.iloc[start - 672:start]
            truth = frame.iloc[start:start + 96]
            forecast = truth.iloc[:, :5]
            predictions = {
                'naive': history.power_mw.to_numpy()[-96:],
                'ridge': baseline.predict(ridge, history, forecast),
                'previous': previous.predict(old, history, forecast),
                'no_history': solution.forecast_power(models, history, forecast, use_history=False),
                'lower': solution.predict(lower, history, forecast),
                'upper': solution.predict(upper, history, forecast),
                'no_volatility': solution.forecast_power(models, history, forecast, use_volatility=False),
                'full': solution.predict(models, history, forecast),
            }
            capacity = truth.capacity_mw.iloc[0]
            assert all(p.shape == (96,) and np.isfinite(p).all() for p in predictions.values())
            assert np.all((predictions['full'] >= 0) & (predictions['full'] <= capacity))
            yield pd.DataFrame(dict(fold=fold, site=site, time=truth.time.to_numpy(),
                                    capacity=capacity, actual=truth.power_mw.to_numpy(), **predictions))


def main():
    OUTPUT.mkdir(exist_ok=True)
    data = pd.read_csv('train.csv', parse_dates=['time']).sort_values(['site', 'time'])
    assert not data.isna().any().any()
    assert data.groupby('site').size().eq(365 * 96).all()
    assert data.groupby('site').time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    points = pd.concat([batch for name, args in FOLDS.items()
                        for batch in evaluate(data, name, *args)], ignore_index=True)
    points.to_csv(OUTPUT / 'predictions.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    errors = points.iloc[:, 5:].sub(points.actual, axis=0).abs().div(points.capacity, axis=0) * 100
    daily = errors.groupby([points.fold, points.site, points.time.dt.date]).mean()
    daily.to_csv(OUTPUT / 'daily.csv')
    sites = daily.groupby(level=[0, 1]).mean()
    sites.to_csv(OUTPUT / 'sites.csv')
    summary = sites.groupby(level=0).mean()
    summary.to_csv(OUTPUT / 'summary.csv')
    print(sites.round(5))
    print(summary.round(6).to_string())
    for name in FOLDS:
        group = daily.loc[name]
        delta = group.full - group.previous
        print(name, 'wins', (delta < 0).sum(), len(group), 'largest loss', delta.idxmax(),
              group.loc[delta.idxmax()].round(5).to_dict())


if __name__ == '__main__':
    main()
