"""Run the frozen models on the test years."""
import esnbtc.threads  # noqa: F401  isort: skip

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from esnbtc import data, experiment as ex, metrics

CFG = ex.load_config()
FROZEN_TEXT = (data.ROOT / "configs/selected.json").read_text()
FROZEN = json.loads(FROZEN_TEXT)
HORIZONS = CFG["horizons"]


@lru_cache(maxsize=2)
def test_data(year_number, kind):
    year = ex.Year(CFG, year_number, kind)
    train = (0, CFG["train_minutes"])
    test = (CFG["train_minutes"], year.length)
    x, y, y_scaler = ex.scale(year, train)
    return year, train, test, x, y, y_scaler


def test_rows(year, test):
    return slice(year.row(test[0]), year.row(test[1] - year.purge))


def score(year, rows, y_std, pred_std, y_scaler, k):
    """Error measures of one horizon; MAE and direction use unscaled log returns."""
    h = HORIZONS[k]
    y = y_std[rows, k]
    zero = np.full_like(y, -y_scaler.mean[k] / y_scaler.std[k])
    raw_y = year.y[rows, k]
    raw_pred = pred_std * y_scaler.std[k] + y_scaler.mean[k]
    traded = year.x[rows.start + h:rows.stop + h, 2] > 0
    return {
        "horizon": h,
        "nrmse": metrics.nrmse(y, pred_std),
        "skill": metrics.skill(y, pred_std, zero),
        "mae": float(np.mean(np.abs(raw_y - raw_pred))),
        "direction": metrics.directional_accuracy(raw_y, raw_pred),
        "nrmse_traded": metrics.nrmse(y[traded], pred_std[traded]),
        "skill_traded": metrics.skill(y[traded], pred_std[traded], zero[traded]),
    }


def run(task):
    """One pass through the year; each horizon may use its own ridge value."""
    year_number, kind, model_name, spec, config, seed, ridges, keep = task
    year, train, test, x, y, y_scaler = test_data(year_number, kind)
    u, pca = ex.inputs_for(spec, year, x, train)
    if model_name == "esn":
        model = ex.EsnModel(spec, seed, FROZEN["reservoir_configs"][config], CFG["units"], CFG["leak"])
    else:
        model = ex.LinearModel(u.shape[1], int(model_name[3:]))
    ex.warm_up(model, u, year, train[0])
    gram = ex.segment_gram(model, u, y, year, *train)
    weights = {a: gram.ridge(a) for a in set(ridges.values())}
    w = np.column_stack([weights[ridges[h]][:, HORIZONS.index(h)] if h in ridges
                         else np.zeros(len(gram.zz)) for h in HORIZONS])
    pred = ex.predict(model, u, w, year, *test)
    rows = test_rows(year, test)
    scores = [score(year, rows, y, pred[:, HORIZONS.index(h)], y_scaler, HORIZONS.index(h))
              for h in ridges]
    for s in scores:
        s.update(year=year_number, price=kind, model=ex.spec_key(model_name, spec), seed=seed, config=config)
    explained = pca.explained.tolist() if pca is not None else None
    return task, scores, pred.astype(np.float32) if keep else None, explained


def build_tasks():
    """Group horizons that share a configuration into one run."""
    tasks = {}

    def add(year, kind, model, spec, h, seed, keep):
        settings = FROZEN["models"][kind][ex.spec_key(model, spec)][str(h)]
        key = (year, kind, model, spec, settings["config"], seed)
        entry = tasks.setdefault(key, [{}, False])
        entry[0][h] = settings["ridge"]
        entry[1] = entry[1] or keep

    for year in CFG["test_years"]:
        for kind in ("close", "typical"):
            chosen = {h: [("set", ex.PRICE_ONLY), ("set", tuple(FROZEN["selected_set"][str(h)])),
                          ("set", ex.ALL_SEVEN)] for h in HORIZONS}
            for h in HORIZONS:
                for spec in chosen[h]:
                    for seed in CFG["final_seeds"]:
                        add(year, kind, "esn", spec, h, seed, True)
                lag = ex.linear_lag(CFG, FROZEN, ex.PRICE_ONLY, h, kind)
                add(year, kind, f"lin{lag}", ("set", ex.PRICE_ONLY), h, 0, True)
                for spec in set(chosen[h]):
                    for n_lags in CFG["linear_lags"]:
                        add(year, kind, f"lin{n_lags}", spec, h, 0, False)
        for seed in CFG["final_seeds"]:
            for spec in [("set", s) for s in ex.ALL_SETS] + ex.PCA_SPECS:
                add(year, "close", "esn", spec, 1, seed, False)
        for s in ex.ALL_SETS:
            for n_lags in CFG["linear_lags"]:
                add(year, "close", f"lin{n_lags}", ("set", s), 1, 0, False)
    return [(*key, ridges, keep) for key, (ridges, keep) in tasks.items()]


def baseline_rows(year_number, kind):
    year, train, test, x, y, y_scaler = test_data(year_number, kind)
    rows = test_rows(year, test)
    logp = np.cumsum(year.x[:, 1])
    index = np.arange(rows.start, rows.stop)
    out = []
    for k, h in enumerate(HORIZONS):
        last = (logp[index] - logp[index - h] - y_scaler.mean[k]) / y_scaler.std[k]
        for name, pred in {
            "zero": np.full(len(index), -y_scaler.mean[k] / y_scaler.std[k]),
            "training_mean": np.zeros(len(index)),
            "last_return": last,
        }.items():
            s = score(year, rows, y, pred, y_scaler, k)
            if name == "zero":
                s["direction"] = None
            s.update(year=year_number, price=kind, model=name, seed=0, config=None)
            out.append(s)
    return out


def year_description(year_number):
    year, train, test, *_ = test_data(year_number, "close")
    out = {}
    for name, (a, b) in {"train": train, "test": test}.items():
        rows = slice(year.row(a), year.row(b))
        r = year.x[rows, 1]
        out[name] = {
            "minutes": b - a,
            "std_return": float(r.std()),
            "lag1_autocorrelation": float(np.corrcoef(r[:-1], r[1:])[0, 1]),
            "share_without_trades": float(np.mean(year.x[rows, 2] == 0)),
        }
    bars = data.load_bars(CFG["data_file"])
    rows, prefix = data.year_slice(bars, year_number, CFG["warmup_days"])
    close = bars["Close"][rows][prefix:]
    out["price_min"], out["price_max"] = float(close.min()), float(close.max())
    return out


def save_predictions(predictions):
    folder = data.ROOT / "results/predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for (year_number, kind), store in predictions.items():
        year, train, test, x, y, y_scaler = test_data(year_number, kind)
        rows = test_rows(year, test)
        arrays = {f"{key}|h{h}": np.stack([p[:, HORIZONS.index(h)] for p in preds])
                  for (key, h), preds in store.items()}
        np.savez_compressed(folder / f"{year_number}_{kind}.npz",
                            timestamp=year.timestamp[rows], target=y[rows].astype(np.float32),
                            target_mean=y_scaler.mean, target_std=y_scaler.std, **arrays)


def main():
    start = time.time()
    tasks = build_tasks()
    tasks.sort(key=lambda t: (t[0], t[1]))
    print(len(tasks), "model runs")
    scores, predictions, explained = [], {}, {}
    with ProcessPoolExecutor(CFG["workers"]) as pool:
        for i, (task, task_scores, pred, pca) in enumerate(pool.map(run, tasks, chunksize=4), 1):
            year_number, kind, model, spec, config, seed, ridges, keep = task
            scores += task_scores
            if pred is not None:
                for h in ridges:
                    store = predictions.setdefault((year_number, kind), {})
                    store.setdefault((ex.spec_key(model, spec), h), []).append(pred)
            if pca is not None:
                explained[str(year_number)] = pca
            if i % 500 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} after {time.time() - start:.0f} s", flush=True)

    for year_number in CFG["test_years"]:
        for kind in ("close", "typical"):
            scores += baseline_rows(year_number, kind)
    pd.DataFrame(scores).to_csv(data.ROOT / "results/test_scores.csv", index=False)
    save_predictions(predictions)

    summary = {
        "selected_json_sha256": hashlib.sha256(FROZEN_TEXT.encode()).hexdigest(),
        "pca_explained_variance": explained,
        "years": {str(y): year_description(y) for y in [CFG["tuning_year"]] + CFG["test_years"]},
    }
    (data.ROOT / "results/test_summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
