"""Training time, one-minute latency and memory of the models, single thread."""
import esnbtc.threads  # noqa: F401  isort: skip

import json
import os
import platform
import subprocess
import time

import numba
import numpy as np

from esnbtc import data, experiment as ex, features

CFG = ex.load_config()
FROZEN = ex.load_selected()
YEAR = CFG["test_years"][0]
REPEATS = 5
STEPS = 5000


def median_time(function):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def processor():
    if platform.system() == "Darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    return platform.processor()


def measure(kind, columns, year, x, y):
    """Training time, one-step latency and stored size of one model."""
    train = (0, CFG["train_minutes"])
    settings = FROZEN["models"]["close"][ex.set_key(kind, columns)]["1"]
    u = x[:, list(columns)]
    trained = {}

    def fit():
        if kind == "esn":
            params = FROZEN["reservoir_configs"][settings["config"]]
            model = ex.EsnModel(("set", columns), 0, params, CFG["units"])
        else:
            model = ex.LinearModel(len(columns), int(kind[3:]))
        ex.warm_up(model, u, year, train[0])
        trained["w"] = ex.segment_gram(model, u, y, year, *train).ridge(settings["ridge"])
        trained["model"] = model

    fit()
    fit_seconds = median_time(fit)
    model, w = trained["model"], trained["w"][:, :1]
    single = u[year.row(train[1]):year.row(train[1]) + STEPS]

    def step():
        for t in range(STEPS):
            model.extended(single[t:t + 1]) @ w

    if kind == "esn":
        res = model.reservoir
        stored = res.w.size + res.win.size + res.b.size + res.x.size + w.size
    else:
        stored = model.history.size + w.size
    return {"inputs": len(columns), "trained_weights": len(w), "train_seconds": fit_seconds,
            "step_microseconds": median_time(step) / STEPS * 1e6, "model_kib": stored * 8 / 1024}


def main():
    ex.prepare_year(CFG, YEAR, "close")
    bars = data.load_bars(CFG["data_file"])
    price = data.price_series(bars, "close")
    rows, _ = data.year_slice(bars, YEAR, CFG["warmup_days"])
    price, volume = price[rows], bars["Volume"][rows]
    r = features.log_returns(price)
    window = CFG["window"]

    preprocessing = {
        "profile_return_volume": median_time(
            lambda: (features.ewma(features.log_returns(price), CFG["ewma_alpha"]), np.log10(1 + volume))),
        "fft_statistics": median_time(lambda: features.fft_statistics(r, window)),
        "energy": median_time(lambda: features.trailing_energy(r, window)),
    }

    year = ex.Year(CFG, YEAR, "close")
    x, y, _ = ex.scale(year, (0, CFG["train_minutes"]))
    chosen = tuple(FROZEN["selected_set"]["1"])
    specs = {"ESN, price only": ("esn", ex.PRICE_ONLY), "ESN, selected set": ("esn", chosen),
             "ESN, seven inputs": ("esn", ex.ALL_SEVEN), "Linear, price only, 10 lags": ("lin10", ex.PRICE_ONLY),
             "Linear, seven inputs, 10 lags": ("lin10", ex.ALL_SEVEN)}
    models = {label: measure(kind, columns, year, x, y) for label, (kind, columns) in specs.items()}
    single_window = r[:window]
    feature_step = median_time(lambda: [features.fft_statistics(single_window, window) for _ in range(1000)]) / 1000
    memory_gib = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30)
    out = {
        "hardware": {"processor": processor(), "memory_gib": memory_gib, "threads": 1,
                     "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__},
        "minutes_preprocessed": len(price),
        "preprocessing_seconds": preprocessing,
        "fft_statistics_step_microseconds": feature_step * 1e6,
        "models": models,
    }
    (data.ROOT / "results/efficiency.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
