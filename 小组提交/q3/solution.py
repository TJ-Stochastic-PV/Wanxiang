"""Three-state day-ahead PV model. All learned parameters come from fit(train)."""
from typing import NamedTuple
import numpy as np

SLOTS = np.arange(96)
TEMPERATURE_CYCLE = 5 * np.cos((SLOTS - 56) * np.pi / 48)
QUANTILES = (np.arange(80) + 0.5) / 80


class WeatherModel(NamedTuple):
    mean: np.ndarray
    variance: np.ndarray
    regression: np.ndarray
    residuals: np.ndarray


class Model(NamedTuple):
    efficiency: dict
    transitions: np.ndarray
    states: list
    threshold: float


def solar_features(ghi, temperature):
    """Jointly estimate daily solar geometry and the temperature-linked cloud index."""
    anomaly = temperature - TEMPERATURE_CYCLE
    centered = anomaly - anomaly.mean(axis=1, keepdims=True)
    daylight = ghi > 0
    first = daylight.argmax(axis=1)
    last = 95 - daylight[:, ::-1].argmax(axis=1)
    midpoint = (first + last) / 2
    duration = (last - first + 1).astype(float)

    # Separable least squares: linear amplitude terms, nonlinear midpoint and duration.
    for _ in range(6):
        offset = SLOTS - midpoint[:, None]
        angle = np.pi * offset / duration[:, None]
        cosine = np.where(abs(angle) < np.pi / 2, np.maximum(np.cos(angle), 0), 0)
        profile = cosine ** 1.18
        design = np.stack([profile, profile * centered], axis=2)
        coeff = (np.linalg.pinv(design) @ ghi[:, :, None])[:, :, 0]
        amplitude = coeff[:, :1] + coeff[:, 1:] * centered
        residual = ghi - profile * amplitude
        slope = 1.18 * cosine ** 0.18 * np.sin(angle) * amplitude * np.pi / duration[:, None]
        jacobian = np.stack([profile, profile * centered, slope,
                             slope * offset / duration[:, None]], axis=2)
        step = (np.linalg.pinv(jacobian) @ residual[:, :, None])[:, :, 0]
        midpoint += np.clip(step[:, 2], -1, 1)
        duration = np.clip(duration + np.clip(step[:, 3], -2, 2), 1, 96)

    reference = profile * np.maximum(100, 760 + 20 * (duration[:, None] - 48))
    # A nearly flat temperature curve cannot identify the slope. Use a level estimate.
    level = ghi.sum(axis=1) / np.maximum(reference.sum(axis=1), 1)
    np.divide(0.3 * coeff[:, 0], coeff[:, 1], out=level, where=coeff[:, 1] > 1)
    signal = level[:, None] + 0.3 * centered
    # Empirical transmission bounds on the course simulator's temperature scale.
    latent = np.log(np.maximum(signal - 0.48 / 2.8, 1e-5)
                    / np.maximum(3.0 / 2.8 - signal, 1e-5))
    mean = latent.mean(axis=1)
    volatility = np.diff(latent, axis=1).std(axis=1)
    temp_offset = anomaly.mean(axis=1) - 13 - 13 * (duration - 48) / 8.4
    return reference, np.column_stack([mean, volatility, temp_offset]), latent - mean[:, None]


def weather_class(reference, stats, observed, threshold):
    strength = observed.sum(axis=1) / np.maximum(reference.sum(axis=1), 1)
    return np.where(stats[:, 1] > threshold, 1, np.where(strength < 0.58, 0, 2))


def power_scale(coef, reference, ghi, temp):
    efficiency = coef[0] + coef[1] * temp + coef[2] * ghi / 1000
    return reference * np.clip(efficiency, 0.5, 1.2) / 1000


def fit_model(train, threshold=0.185):
    efficiency = {}
    counts = np.full((3, 3), 2.0)
    batches = []
    for site, frame in train.groupby('site'):
        frame = frame.sort_values('time')
        obs = frame.lmd_ghi.to_numpy() / 1000
        power = (frame.power_mw / frame.capacity_mw).to_numpy()
        design = obs[:, None] * np.column_stack([np.ones(len(obs)), frame.lmd_temp, obs])
        coef = np.linalg.lstsq(design, power, rcond=None)[0]
        efficiency[site] = coef
        ghi = frame.nwp_ghi.to_numpy().reshape(-1, 96)
        temp = frame.nwp_temp.to_numpy().reshape(-1, 96)
        reference, stats, deviation = solar_features(ghi, temp)
        labels = weather_class(reference, stats, obs.reshape(-1, 96) * 1000, threshold)
        np.add.at(counts, (labels[:-1], labels[1:]), 1)
        scale = power_scale(coef, reference, ghi, temp)
        target = power.reshape(-1, 96) / np.maximum(scale, 0.005)
        batches.append((labels[1:], stats[1:], deviation[1:], target[1:], reference[1:]))

    labels, stats, deviation, target, reference = [np.concatenate(col) for col in zip(*batches)]
    states = []
    for label in range(3):
        selected = labels == label
        if selected.sum() < 2:
            selected = np.ones(len(labels), dtype=bool)
        daily = stats[selected]
        valid = reference[selected] > 100
        days, slots = np.where(valid)
        design = np.column_stack([np.ones(len(days)), daily[days, 0],
                                  deviation[selected][days, slots], daily[days, 2]])
        response = target[selected][valid]
        coef = np.linalg.lstsq(design, response, rcond=None)[0]
        residuals = np.quantile(response - design @ coef, QUANTILES)
        variance = np.maximum(daily.var(axis=0, ddof=1), 1e-8)
        states.append(WeatherModel(daily.mean(axis=0), variance, coef, residuals))
    return Model(efficiency, counts / counts.sum(axis=1, keepdims=True), states, threshold)


def fit(train):
    return fit_model(train)


def forecast_power(model, history, forecast, use_history=True, use_volatility=True):
    ghi = forecast.nwp_ghi.to_numpy()
    if not np.any(ghi > 0):
        return np.zeros(96)
    temp = forecast.nwp_temp.to_numpy()
    yesterday = history.iloc[-96:]
    reference, stats, deviation = solar_features(
        np.stack([yesterday.nwp_ghi.to_numpy(), ghi]),
        np.stack([yesterday.nwp_temp.to_numpy(), temp]))
    prior = np.full(3, 1 / 3)
    if use_history:
        label = weather_class(reference[:1], stats[:1], yesterday.lmd_ghi.to_numpy()[None, :],
                              model.threshold)[0]
        prior = model.transitions[label]
    log_prob = np.log(prior)
    components = []
    for index, state in enumerate(model.states):
        log_loss = np.log(state.variance) + (stats[1] - state.mean) ** 2 / state.variance
        if not use_volatility:
            log_loss[1] = 0
        log_prob[index] -= 0.5 * log_loss.sum()
        # Temperature is a nuisance covariate in the regression. Predict at its seasonal norm.
        intercept, level, local, _ = state.regression
        center = intercept + level * stats[1, 0] + local * deviation[1]
        components.append(center[:, None] + state.residuals)

    # The weighted median minimizes expected absolute error under the mixture.
    values = np.concatenate(components, axis=1)
    order = values.argsort(axis=1)
    weights = np.repeat(np.exp(log_prob - log_prob.max()), len(QUANTILES))
    cumulative = weights[order].cumsum(axis=1)
    rank = (cumulative < cumulative[:, -1:] / 2).sum(axis=1)
    median = values[SLOTS, order[SLOTS, rank]]
    coef = model.efficiency[forecast.site.iloc[0]]
    scale = power_scale(coef, reference[1], ghi, temp)
    ratio = np.where(ghi > 0, np.clip(median * scale, 0, 1), 0)
    return ratio * forecast.capacity_mw.to_numpy()


def predict(models, history, forecast):
    return forecast_power(models, history, forecast)

