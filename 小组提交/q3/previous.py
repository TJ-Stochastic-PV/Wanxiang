"""Daylight-aligned conditional median for next-day PV power."""
import numpy as np

PHASE = (np.arange(48) + 0.5) / 48


def daylight(ghi):
    positive = np.flatnonzero(ghi > 0)
    if positive.size == 0:
        return np.arange(96) / 96, np.zeros(96)
    first, last = positive[[0, -1]]
    length = last - first + 1
    peak = max(100, 760 + 20 * (length - 48))
    phase = (np.arange(96) - first + 0.5) / length
    shape = np.sin(np.pi * np.clip(phase, 0, 1)) ** 1.15
    return phase, peak * shape


def weather(ghi):
    phase, clear = daylight(ghi)
    if not clear.any():
        return 0.0, 0.0
    level = ghi.sum() / clear.sum()
    roughness = np.linalg.norm(np.diff(ghi, 2)) / np.linalg.norm(clear)
    return level, roughness


def features(ghi, yesterday):
    phase, clear = daylight(ghi)
    level, _ = weather(ghi)
    # Remove the daylight trend before measuring relative short-term fluctuations.
    residual = ghi - level * clear
    roughness = np.linalg.norm(np.diff(residual, 2)) / np.linalg.norm(level * clear)
    previous, variation = weather(yesterday)
    local = (ghi - level * clear) / (clear + 100)
    spread = np.linalg.norm(residual) / np.linalg.norm(clear)
    stats = np.array([level, roughness, previous, variation, spread])
    return stats, np.interp(PHASE, phase, local)


def efficiency(model, ghi, temp):
    return np.clip(model[0] + model[1] * temp + model[2] * ghi / 1000, 0.5, 1.2)


def fit(train):
    coefficients = {}
    daily, local, targets = [], [], []
    for site, data in train.groupby('site'):
        data = data.sort_values('time')
        measured = data.lmd_ghi.to_numpy()
        ratio = (data.power_mw / data.capacity_mw).to_numpy()
        design = measured[:, None] / 1000 * np.column_stack(
            [np.ones(len(data)), data.lmd_temp, measured / 1000])
        coef = np.linalg.lstsq(design, ratio, rcond=None)[0]
        coefficients[site] = coef
        obs = measured.reshape(-1, 96)
        forecasts = data.nwp_ghi.to_numpy().reshape(-1, 96)
        temp = data.nwp_temp.to_numpy().reshape(-1, 96)
        power = ratio.reshape(-1, 96)
        for i in range(1, len(obs)):
            stats, deviation = features(forecasts[i], obs[i - 1])
            phase, clear = daylight(forecasts[i])
            scale = clear * efficiency(coef, forecasts[i], temp[i]) / 1000
            target = power[i] / np.maximum(scale, 0.005)
            daily.append(stats)
            local.append(deviation)
            targets.append(np.interp(PHASE, phase, target))
    values = np.array(targets)
    order = values.argsort(axis=0)
    sorted_targets = np.take_along_axis(values, order, axis=0)
    return coefficients, np.array(daily), np.array(local), order, sorted_targets


def estimate(models, stats, deviation, widths):
    _, days, local, order, values = models
    distance = np.sum(((days - stats) / widths[:5]) ** 2, axis=1)
    distance = distance[:, None] + ((local - deviation) / widths[5]) ** 2
    weights = np.exp(-0.5 * (distance - distance.min(axis=0)))
    # Target ranks are fixed at training time. Only the weights depend on the case.
    cumulative = np.take_along_axis(weights, order, axis=0).cumsum(axis=0)
    median = (cumulative < cumulative[-1] / 2).sum(axis=0)
    curve = values[median, np.arange(len(PHASE))]
    smooth = np.convolve(np.pad(curve, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    return smooth + 0.3 * deviation + 0.3 * (curve - smooth)


# Forecast level, roughness, yesterday level and roughness, spread, local deviation.
WIDTHS = (0.11, 0.015, 0.40, 0.16, 0.03, 0.09)


def forecast_power(models, history, forecast, widths):
    ghi = forecast.nwp_ghi.to_numpy()
    if not np.any(ghi > 0):
        return np.zeros(96)
    yesterday = history.lmd_ghi.to_numpy()[-96:]
    stats, deviation = features(ghi, yesterday)
    median = estimate(models, stats, deviation, widths)
    phase, clear = daylight(ghi)
    coef = models[0][forecast.site.iloc[0]]
    scale = clear * efficiency(coef, ghi, forecast.nwp_temp.to_numpy()) / 1000
    ratio = np.clip(scale * np.interp(phase, PHASE, median), 0, 1)
    return forecast.capacity_mw.to_numpy() * np.where(ghi > 0, ratio, 0)


def predict(models, history, forecast):
    return forecast_power(models, history, forecast, WIDTHS)

