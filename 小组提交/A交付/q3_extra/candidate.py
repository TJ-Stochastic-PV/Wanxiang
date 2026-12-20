"""第三题预实验候选：气象驱动基线 + 最近7天同刻历史残差校准。

这是供C选择的独立候选，不覆盖学生包文件。fit只使用传入训练数据；predict只使用
当前样本的history和forecast，不读取文件、不使用预测日实测字段。
"""
import numpy as np


def fit(train):
    models = {}
    for site, df in train.groupby("site"):
        x = df["nwp_ghi"].to_numpy(dtype=float) / 1000.0
        y = (df["power_mw"] / df["capacity_mw"]).to_numpy(dtype=float)
        models[site] = float((x @ y) / (x @ x + 1.0))
    return models


def _base(models, site, nwp_ghi, capacity):
    ratio = np.clip(models[site] * np.asarray(nwp_ghi, dtype=float) / 1000.0, 0.0, 1.0)
    return ratio * np.asarray(capacity, dtype=float)


def predict(models, history, forecast):
    """返回按forecast原顺序排列的96个MW预测值。"""
    site = forecast.site.iloc[0]
    base_forecast = _base(models, site, forecast.nwp_ghi, forecast.capacity_mw)
    hist = history.iloc[-672:]
    hist_base = _base(models, site, hist.nwp_ghi, hist.capacity_mw)
    residual_ratio = (
        (hist.power_mw.to_numpy(dtype=float) - hist_base)
        / hist.capacity_mw.to_numpy(dtype=float)
    )
    # 7天同一15分钟位置的平均残差；收缩一半，避免单个样本过校准。
    slot = hist.time.dt.hour.to_numpy() * 4 + hist.time.dt.minute.to_numpy() // 15
    fslot = forecast.time.dt.hour.to_numpy() * 4 + forecast.time.dt.minute.to_numpy() // 15
    correction = np.zeros(len(forecast), dtype=float)
    for i, quarter in enumerate(fslot):
        values = residual_ratio[slot == quarter]
        correction[i] = 0.5 * values.mean() if len(values) else 0.0
    correction = np.clip(correction, -0.15, 0.15)
    return np.clip(base_forecast / forecast.capacity_mw.to_numpy() + correction, 0.0, 1.0) * forecast.capacity_mw.to_numpy()


def predict_no_history_calibration(models, history, forecast):
    """消融版本：同一气象驱动模型，不使用history残差。"""
    site = forecast.site.iloc[0]
    return np.clip(
        _base(models, site, forecast.nwp_ghi, forecast.capacity_mw),
        0.0,
        forecast.capacity_mw.to_numpy(dtype=float),
    )
