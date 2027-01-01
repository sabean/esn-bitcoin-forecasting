"""Tune every model on 2016 and freeze the selected settings in configs/selected.json."""
import esnbtc.threads  # noqa: F401  isort: skip

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from esnbtc import data, experiment as ex

CFG = ex.load_config()


def run(task):
    kind, model_name, spec, config, leak = task
    year, blocks, x, y, _ = ex.tuning_data(kind)
    u, _ = ex.inputs_for(spec, year, x, blocks[0])
    if model_name == "esn":
        params = ex.reservoir_configs(CFG)[config]
        model = ex.EsnModel(spec, CFG["tuning_reservoir_seed"], params, CFG["units"], leak)
    else:
        model = ex.LinearModel(u.shape[1], int(model_name[3:]))
    sse, grams = ex.validate(model, u, y, year, blocks, CFG["ridge"])
    return task, sse.sum(axis=1), sum(g.n for g in grams[1:])


def baseline_scores(kind):
    year, rows, y, y_scaler = ex.validation_targets(kind)
    zero = (0 - y_scaler.mean) / y_scaler.std
    logp = np.cumsum(year.x[:, 1])
    out = {}
    for k, h in enumerate(CFG["horizons"]):
        var = y[:, k].var()
        last = (logp[rows] - logp[rows - h] - y_scaler.mean[k]) / y_scaler.std[k]
        out[str(h)] = {
            "zero": float(np.sqrt(np.mean((y[:, k] - zero[k]) ** 2) / var)),
            "training_mean": float(np.sqrt(np.mean(y[:, k] ** 2) / var)),
            "last_return": float(np.sqrt(np.mean((y[:, k] - last) ** 2) / var)),
        }
    return out


def execute(pool, tasks, label):
    start = time.time()
    results = []
    for i, result in enumerate(pool.map(run, tasks, chunksize=1), 1):
        results.append(result)
        if i % 200 == 0 or i == len(tasks):
            print(f"{label}: {i}/{len(tasks)} after {time.time() - start:.0f} s", flush=True)
    return results


def select(results):
    """Best (config, ridge) per model and horizon by pooled validation error."""
    best, rows = {}, []
    targets = {kind: ex.validation_targets(kind)[2] for kind in {r[0][0] for r in results}}
    for (kind, model_name, spec, config, leak), sse, n in results:
        nrmse = np.sqrt(sse / n / targets[kind].var(axis=0))
        for k, h in enumerate(CFG["horizons"]):
            i = int(np.argmin(nrmse[:, k]))
            rows.append({"price": kind, "model": ex.spec_key(model_name, spec), "config": config,
                         "leak": leak, "horizon": h, "ridge": CFG["ridge"][i], "val_nrmse": nrmse[i, k]})
    table = pd.DataFrame(rows)
    main_runs = table[table.leak == CFG["leak"]]
    for (kind, model, h), group in main_runs.groupby(["price", "model", "horizon"]):
        r = group.loc[group.val_nrmse.idxmin()]
        best.setdefault(kind, {}).setdefault(model, {})[str(h)] = {
            "config": None if pd.isna(r.config) else int(r.config),
            "ridge": float(r.ridge), "val_nrmse": float(r.val_nrmse)}
    return best, table


def selected_set(best, kind, h):
    candidates = [s for s in ex.ALL_SETS if ex.set_key("esn", s) in best[kind]]
    return min(candidates, key=lambda s: best[kind][ex.set_key("esn", s)][str(h)]["val_nrmse"])


def main():
    for kind in ("close", "typical"):
        for year in [CFG["tuning_year"]] + CFG["test_years"]:
            ex.prepare_year(CFG, year, kind)

    n = range(CFG["n_configs"])
    leak = CFG["leak"]
    with ProcessPoolExecutor(CFG["workers"]) as pool:
        specs = [("set", s) for s in ex.ALL_SETS] + ex.PCA_SPECS
        tasks = [("close", "esn", s, c, leak) for s in specs for c in n]
        tasks += [("close", f"lin{lag}", ("set", s), None, leak)
                  for s in ex.ALL_SETS for lag in CFG["linear_lags"]]
        results = execute(pool, tasks, "close")
        best, _ = select(results)
        chosen = {str(h): selected_set(best, "close", h) for h in CFG["horizons"]}

        sets = sorted({ex.PRICE_ONLY, ex.ALL_SEVEN, *chosen.values()})
        tasks = [("typical", "esn", ("set", s), c, leak) for s in sets for c in n]
        tasks += [("typical", f"lin{lag}", ("set", s), None, leak)
                  for s in sets for lag in CFG["linear_lags"]]
        results += execute(pool, tasks, "typical")

        leak_tasks = []
        for s in sorted({ex.PRICE_ONLY, chosen["1"]}):
            config = best["close"][ex.set_key("esn", s)]["1"]["config"]
            leak_tasks += [("close", "esn", ("set", s), config, a) for a in CFG["sensitivity_leaks"]]
        results += execute(pool, leak_tasks, "leak")

    best, table = select(results)
    table.to_csv(data.ROOT / "results/tuning_all.csv.gz", index=False)
    frozen = {
        "models": best,
        "selected_set": {h: list(s) for h, s in chosen.items()},
        "selected_set_names": {h: ex.set_name(s) for h, s in chosen.items()},
        "reservoir_configs": ex.reservoir_configs(CFG),
    }
    text = json.dumps(frozen, indent=1, sort_keys=True) + "\n"
    (data.ROOT / "configs/selected.json").write_text(text)
    baselines = {kind: baseline_scores(kind) for kind in ("close", "typical")}
    (data.ROOT / "results/tuning_baselines.json").write_text(json.dumps(baselines, indent=1) + "\n")
    print("selected sets:", frozen["selected_set_names"])
    print("selected.json sha256:", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
