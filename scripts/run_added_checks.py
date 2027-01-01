"""Two checks added after the test run.

1. Autoregression on the raw one-minute returns as a further baseline. Its ridge value is
   selected on the 2016 validation blocks, like that of the other linear models.
2. A simulated random walk run through the same models, to isolate the effect of
   averaging High, Low and Close.
"""
import esnbtc.threads  # noqa: F401  isort: skip

import json

import numpy as np
import pandas as pd

import run_test
from esnbtc import data, experiment as ex, features, metrics, simulate

CFG = ex.load_config()
FROZEN = ex.load_selected()
LAGS = [1, 10]
TRADES = [3, 10, 30, 100, 600]
MINUTES = 525_600
RETURN = [1]  # column of the raw return in the feature matrix


def tune_ridge(lags):
    year, blocks, x, y, _ = ex.tuning_data("close")
    sse, _ = ex.validate(ex.LinearModel(1, lags), x[:, RETURN], y, year, blocks, CFG["ridge"])
    return CFG["ridge"][int(np.argmin(sse.sum(axis=1)[:, 0]))]


def fit_and_predict(model, u, y, year, ridge):
    """One-minute forecasts of the part after the first train_minutes."""
    train, test = (0, CFG["train_minutes"]), (CFG["train_minutes"], year.length)
    ex.warm_up(model, u, year, 0)
    w = ex.segment_gram(model, u, y, year, *train).ridge(ridge)
    return ex.predict(model, u, w, year, *test)[:, 0], run_test.test_rows(year, test)


def raw_return_baselines(ridges):
    scores, comparison = [], {}
    boot = CFG["bootstrap"]
    k = CFG["horizons"].index(1)
    for number in CFG["test_years"]:
        year, train, test, x, y, y_scaler = run_test.test_data(number, "close")
        with np.load(data.ROOT / f"results/predictions/{number}_close.npz") as z:
            esn = np.mean((z["target"][:, k] - z[f"{ex.set_key('esn', ex.PRICE_ONLY)}|h1"].astype(float)) ** 2, axis=0)
        for lags in LAGS:
            pred, rows = fit_and_predict(ex.LinearModel(1, lags), x[:, RETURN], y, year, ridges[lags])
            score = run_test.score(year, rows, y, pred, y_scaler, k)
            score.update(year=number, price="close", model=f"lin{lags}|raw", seed=0, config=None)
            scores.append(score)
            comparison[f"{number}_{lags}"] = metrics.block_bootstrap(
                esn, (y[rows, k] - pred) ** 2, boot["blocks"][0], boot["resamples"],
                np.random.default_rng(boot["seed"]))
    return scores, comparison


def synthetic_year(price):
    """Price profile and one-minute target of a synthetic series, scaled on the training part."""
    r = features.log_returns(price)
    x = np.column_stack([features.ewma(r, CFG["ewma_alpha"]), r])
    y = features.targets(price, [1])
    year = ex.Year.from_arrays(x, y, prefix=0, first=0, purge=CFG["purge"])
    x, y, _ = ex.scale(year, (0, CFG["train_minutes"]))
    return year, x, y


def random_walk(ridges):
    rows_out = []
    for trades in TRADES:
        bars = simulate.random_walk_bars(MINUTES, trades, seed=trades)
        prices = {"close": bars["Close"], "typical": (bars["High"] + bars["Low"] + bars["Close"]) / 3}
        for kind, price in prices.items():
            year, x, y = synthetic_year(price)
            zero_mean = features.targets(price, [1])[:CFG["train_minutes"] - CFG["purge"], 0]
            zero = -zero_mean.mean() / zero_mean.std()

            def skill(model, u, ridge):
                pred, rows = fit_and_predict(model, u, y, year, ridge)
                return metrics.skill(y[rows, 0], pred, np.full(len(pred), zero))

            settings = FROZEN["models"][kind][ex.set_key("esn", ex.PRICE_ONLY)]["1"]
            params = FROZEN["reservoir_configs"][settings["config"]]
            esn = [skill(ex.EsnModel(("set", ex.PRICE_ONLY), seed, params, CFG["units"]), x[:, [0]],
                         settings["ridge"]) for seed in CFG["final_seeds"]]
            r = year.x[CFG["train_minutes"]:, 1]
            rows_out.append({"trades": trades, "price": kind,
                             "lag1_autocorrelation": float(np.corrcoef(r[:-1], r[1:])[0, 1]),
                             "skill_ar10": skill(ex.LinearModel(1, 10), x[:, RETURN], ridges[10]),
                             "skill_esn": float(np.mean(esn))})
            print(rows_out[-1], flush=True)
    return rows_out


def main():
    ridges = {lags: tune_ridge(lags) for lags in LAGS}
    scores, comparison = raw_return_baselines(ridges)
    pd.DataFrame(scores).to_csv(data.ROOT / "results/added_raw_return_scores.csv", index=False)
    out = {"ridge": {str(k): v for k, v in ridges.items()}, "esn_price_only_against_raw_ar": comparison}
    (data.ROOT / "results/added_checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(pd.DataFrame(scores)[["year", "model", "skill", "nrmse", "direction"]].to_string(index=False))
    pd.DataFrame(random_walk(ridges)).to_csv(data.ROOT / "results/added_random_walk.csv", index=False)


if __name__ == "__main__":
    main()
