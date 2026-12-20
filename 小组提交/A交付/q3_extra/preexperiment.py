"""第三题候选方法的公平、严格时间前推预实验。"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import candidate

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent.parent / "q3" / "train.csv"


def cases_for_day(data, target):
    target = pd.Timestamp(target)
    start = target - pd.Timedelta(days=7)
    train = data[data.time < start].copy()
    cases, truths = [], []
    for site, block in data[(data.time >= start) & (data.time < target + pd.Timedelta(days=1))].groupby("site"):
        block = block.sort_values("time")
        assert len(block) == 8 * 96
        cases.append((site, train, block.iloc[:672].copy(), block.iloc[672:, :5].copy()))
        truths.append(block.iloc[672:].copy())
    return cases, pd.concat(truths, ignore_index=True)


def evaluate(data, target, method):
    cases, truth = cases_for_day(data, target)
    model = candidate.fit(cases[0][1])
    rows = []
    for site, _, history, forecast in cases:
        if method == "candidate_calibrated":
            pred = candidate.predict(model, history, forecast)
        elif method == "candidate_no_history":
            pred = candidate.predict_no_history_calibration(model, history, forecast)
        elif method == "original_solution":
            from importlib.util import spec_from_file_location, module_from_spec
            spec = spec_from_file_location("original_solution", ROOT.parent.parent / "q3" / "baseline.py")
            original = module_from_spec(spec); spec.loader.exec_module(original)
            om = original.fit(cases[0][1]); pred = original.predict(om, history, forecast)
        elif method == "SeasonalNaive":
            pred = history.power_mw.to_numpy(dtype=float)[-96:]
        else:
            raise ValueError(method)
        pred = np.asarray(pred, dtype=float)
        assert pred.shape == (96,) and np.isfinite(pred).all()
        rows.append(pd.DataFrame({"site": site, "prediction_mw": pred}))
    pred = pd.concat(rows, ignore_index=True)
    pred["truth_mw"] = truth.power_mw.to_numpy()
    pred["capacity_mw"] = truth.capacity_mw.to_numpy()
    pred["abs_error_mw"] = (pred.prediction_mw - pred.truth_mw).abs()
    station = pred.groupby("site").apply(lambda x: (x.abs_error_mw.mean() / x.capacity_mw.iloc[0] * 100), include_groups=False)
    return {"target": str(pd.Timestamp(target).date()), "method": method,
            "station_nmae_pct": {k: round(float(v), 6) for k, v in station.items()},
            "overall_nmae_pct": round(float(station.mean()), 6), "samples": 3, "points": 288}


def main():
    data = pd.read_csv(DATA, parse_dates=["time"])
    targets = ["2025-03-08", "2025-06-07", "2025-09-06", "2025-12-07"]
    methods = ["SeasonalNaive", "original_solution", "candidate_no_history", "candidate_calibrated"]
    results = [evaluate(data, target, method) for target in targets for method in methods]
    (ROOT / "preexperiment_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("target,method,A_nMAE_pct,B_nMAE_pct,C_nMAE_pct,overall_nMAE_pct")
    for r in results:
        s = r["station_nmae_pct"]
        print(f"{r['target']},{r['method']},{s['A']:.6f},{s['B']:.6f},{s['C']:.6f},{r['overall_nmae_pct']:.6f}")


if __name__ == "__main__":
    main()
