"""第二题：复用 q1 滚动预测，比较两种已有方法与 SeasonalMedian7。

场景按预测时距划分：lead 1--48（前12小时）和49--96（后12小时）。
每个场景都只使用 q1 中已经产生的同一批 (unique_id, origin, ds, lead) 记录。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = ("SeasonalNaive", "AutoRidge")
ALL_METHODS = (*METHODS, "SeasonalMedian7")
KEYS = ["unique_id", "origin", "ds", "lead"]


def find_forecast_file(q1_dir: Path) -> Path:
    candidates = [
        q1_dir / "test_comparison_forecasts.csv",
        q1_dir / "test_forecasts.csv",
        q1_dir / "forecasts.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "未找到 q1 预测文件；请将 q1 原始输出放在 A交付/q1/raw，"
        "优先使用 test_comparison_forecasts.csv。"
    )


def load_source(source: Path) -> pd.DataFrame:
    frame = pd.read_csv(source)
    rename = {"date_time": "ds", "power": "y", "timestamp": "ds"}
    frame = frame.rename(columns={k: v for k, v in rename.items() if k in frame})
    if "ds" not in frame or "y" not in frame:
        raise ValueError(f"数据文件缺少 ds/date_time 或 y/power：{source}")
    frame["ds"] = pd.to_datetime(frame["ds"])
    if "unique_id" not in frame:
        frame["unique_id"] = "PVOD"
    keep = ["unique_id", "ds", "y"]
    for col in ("lmd_totalirrad", "nwp_globalirrad"):
        if col in frame:
            keep.append(col)
    return frame[keep].drop_duplicates(["unique_id", "ds"])


def load_q1(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"unique_id", "origin", "ds", "lead", "y"}
    missing = required - set(frame)
    if missing:
        raise ValueError(f"q1 预测文件缺少列 {sorted(missing)}：{path}")
    frame["origin"] = pd.to_datetime(frame["origin"])
    frame["ds"] = pd.to_datetime(frame["ds"])
    frame["lead"] = pd.to_numeric(frame["lead"], errors="raise").astype(int)
    # energy-expert 的 test_comparison_forecasts 是 long 格式；兼容单模型 wide 格式。
    if "model" not in frame:
        model_columns = [m for m in METHODS if m in frame]
        if not model_columns:
            raise ValueError("q1 文件既没有 model 列，也没有 SeasonalNaive/AutoRidge 列")
        frame = frame.melt(
            id_vars=[c for c in frame if c not in model_columns],
            value_vars=model_columns,
            var_name="model",
            value_name="y_pred",
        )
    if "y_pred" not in frame:
        raise ValueError("q1 预测文件缺少 y_pred 列")
    frame = frame[frame.model.isin(METHODS)].copy()
    frame["y_pred"] = pd.to_numeric(frame["y_pred"], errors="coerce")
    if not np.isfinite(frame[["y","y_pred"]]).all().all() or frame.duplicated(KEYS+["model"]).any():
        raise ValueError("非有限值或重复预测")
    check = frame.groupby(KEYS).agg(models=("model","nunique"),truth=("y","nunique"))
    if len(check)!=3072 or not check.models.eq(2).all() or not check.truth.eq(1).all():
        raise ValueError("两方法须逐点对齐于相同的3072组测试值")
    if not frame.lead.between(1,96).all() or not (frame.ds-frame.origin==pd.to_timedelta(frame.lead*15,unit="min")).all():
        raise ValueError("预测时距不一致")
    if frame.empty:
        raise ValueError("q1 文件中没有 SeasonalNaive 和 AutoRidge 的有效预测")
    return frame


def add_seasonal_median(q1: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Use the median of the same quarter-hour in the preceding seven days."""
    base = q1[KEYS].drop_duplicates().merge(
        q1[KEYS + ["y"]].drop_duplicates(KEYS), on=KEYS, how="left", validate="one_to_one"
    )
    lookup = source.set_index(["unique_id", "ds"])["y"]
    values = []
    day = pd.Timedelta(days=1)
    for row in base.itertuples(index=False):
        prior = []
        for k in range(1, 8):
            key = (row.unique_id, pd.Timestamp(row.ds) - k * day)
            if key in lookup.index:
                prior.append(float(lookup.loc[key]))
        values.append(float(np.median(prior)) if len(prior) == 7 else np.nan)
    base["y_pred"] = values
    base["model"] = "SeasonalMedian7"
    if base.y_pred.isna().any():
        raise ValueError("部分窗口缺少前7日同相位观测，无法保持三种方法相同样本")
    return base


def evaluate(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["abs_error"] = (frame.y - frame.y_pred).abs()
    frame["sq_error"] = (frame.y - frame.y_pred) ** 2
    frame["scene"] = np.where(frame.lead <= 48, "前48点（前12小时）", "后48点（后12小时）")
    result = (
        frame.groupby(["model", "scene"], as_index=False)
        .agg(
            n=("abs_error", "size"),
            mae=("abs_error", "mean"),
            rmse=("sq_error", lambda x: float(np.sqrt(np.mean(x)))),
            max_abs_error=("abs_error", "max"),
        )
        .sort_values(["scene", "mae", "model"])
    )
    return result


def plot_worst(frame: pd.DataFrame, output: Path) -> dict:
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    frame = frame.copy()
    frame["abs_error"] = (frame.y - frame.y_pred).abs()
    # 以所有方法的窗口平均误差选择一个共同窗口，保持典型时段可比。
    window = frame.groupby(["unique_id", "origin"], as_index=False).abs_error.mean()
    row = window.sort_values("abs_error", ascending=False).iloc[0]
    chosen = frame[(frame.unique_id == row.unique_id) & (frame.origin == row.origin)]
    pivot = chosen.pivot_table(index="ds", columns="model", values="y_pred", aggfunc="first")
    actual = chosen.drop_duplicates("ds").set_index("ds").y
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(actual.index, actual, color="black", linewidth=2, label="实测功率")
    for name, style in (("SeasonalNaive", "--"), ("AutoRidge", "-"), ("SeasonalMedian7", ":")):
        if name in pivot:
            ax.plot(pivot.index, pivot[name], linestyle=style, linewidth=1.4, label=name)
    ax.set_title(f"典型大误差窗口：{row.unique_id}，origin={pd.Timestamp(row.origin):%Y-%m-%d %H:%M}",pad=34)
    ax.set_xlabel("时间"); ax.set_ylabel("功率（原始数据单位，数据未标明）")
    ax.grid(alpha=.25); ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,1.01),frameon=False); fig.tight_layout()
    path = output / "worst_window.png"
    fig.savefig(path, dpi=180); plt.close(fig)
    return {"unique_id": row.unique_id, "origin": str(pd.Timestamp(row.origin)), "mean_abs_error": float(row.abs_error), "path": str(path.name)}


def write_analysis(frame: pd.DataFrame, source: pd.DataFrame, output: Path, worst: dict) -> None:
    frame = frame.copy()
    frame = frame[(frame.unique_id == worst["unique_id"]) & (frame.origin == pd.Timestamp(worst["origin"]))].copy()
    frame["abs_error"] = (frame.y - frame.y_pred).abs()
    top = frame.sort_values("abs_error", ascending=False).head(6)
    source = source.set_index(["unique_id", "ds"])
    lines = [
        "# 典型大误差时段实测分析",
        "",
        f"共同窗口：{worst['unique_id']}，origin={worst['origin']}；图中三种方法使用相同的96个目标时间戳。",
        "所有窗口均从17:45开始，前48点截至次日05:30，后48点始于05:45。两段覆盖的发电时段不同，时距效应和时刻效应相互混杂。",
        "",
        "逐点绝对误差最大的记录：",
        "",
        "|方法|目标时间|lead|实测功率|预测功率|绝对误差|实测辐照度|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in top.itertuples(index=False):
        key = (row.unique_id, pd.Timestamp(row.ds))
        irr = source.loc[key, "lmd_totalirrad"] if key in source.index and "lmd_totalirrad" in source else np.nan
        lines.append(f"|{row.model}|{pd.Timestamp(row.ds):%Y-%m-%d %H:%M}|{row.lead}|{row.y:.4f}|{row.y_pred:.4f}|{row.abs_error:.4f}|{float(irr):.4f}|")
    lines += [
        "",
        "6月4日06:15的实测总辐照度由前一天同刻的889降至75，功率由3.6246降至0.4008。三种方法都依赖历史功率，未能及时反映当天的低辐照。七日中位数可以减弱前一天单次异常的影响，但在当天出力偏离近期典型水平时会持续高估。实测辐照度仅用于事后解释，数值按原字段记录。",
    ]
    (output / "worst_window_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q1-dir", type=Path, default=Path(__file__).parents[1] / "q1" / "raw")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    q1_path = find_forecast_file(args.q1_dir)
    if args.data is None:
        for candidate in (
            Path(__file__).parents[1] / "q1" / "vendor" / "dataset" / "PVOD" / "station00.csv",
            Path(__file__).parents[2] / "Wanxiang" / "packages" / "energy-expert" / "dataset" / "PVOD" / "station00.csv",
        ):
            if candidate.exists():
                args.data = candidate.resolve(); break
    if args.data is None:
        raise FileNotFoundError("未找到 station00.csv，请用 --data 指定")
    q1 = load_q1(q1_path)
    source = load_source(args.data)
    median = add_seasonal_median(q1, source)
    q1 = q1[q1.model.isin(METHODS)].copy()
    counts = q1.groupby("model")[KEYS].apply(lambda x: len(x.drop_duplicates()))
    if set(counts.index) != set(METHODS) or counts.nunique() != 1:
        raise ValueError(f"已有两种方法的样本数不一致：{counts.to_dict()}")
    combined = pd.concat([q1[KEYS + ["model", "y", "y_pred"]], median], ignore_index=True)
    combined = combined.sort_values(KEYS + ["model"])
    combined.to_csv(args.output / "aligned_forecasts.csv", index=False)
    summary = evaluate(combined)
    summary.to_csv(args.output / "scenario_summary.csv", index=False)
    worst = plot_worst(combined, args.output)
    write_analysis(combined, source, args.output, worst)
    metadata = {"q1_forecast_file": "../q1/raw/" + q1_path.name, "source_file": "../q1/vendor/dataset/PVOD/" + args.data.name, "n_windows": int(q1[["unique_id", "origin"]].drop_duplicates().shape[0]), "n_points_per_method": int(q1.groupby("model").size().iloc[0]), "methods": list(ALL_METHODS), "horizon": 96, "scenes": {"前48点（前12小时）": "lead 1-48（含白天与夜间）", "后48点（后12小时）": "lead 49-96（含白天与夜间）"}, "worst_window": worst}
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
