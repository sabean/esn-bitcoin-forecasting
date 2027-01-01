"""Figures of the paper, drawn only from saved results."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from esnbtc import data, experiment as ex, features

CFG = ex.load_config()
ROOT = data.ROOT
FROZEN = json.loads((ROOT / "configs/selected.json").read_text())
SUMMARY = json.loads((ROOT / "results/test_summary.json").read_text())
SCORES = pd.read_csv(ROOT / "results/test_scores.csv")
MEAN = SCORES.groupby(["price", "horizon", "model", "year"], as_index=False)[["nrmse", "skill"]].mean()
TUNING = pd.read_csv(ROOT / "results/tuning_all.csv.gz")
BASE = json.loads((ROOT / "results/tuning_baselines.json").read_text())
YEARS = CFG["test_years"]
LABELS = ["profile", "first difference", "volume", "FFT max", "FFT median", "FFT min", "energy"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(ROOT / f"figures/{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(ROOT / f"figures/{name}.png", dpi=150)
    plt.close(fig)


key = ex.set_key


def skill(model, year, price="close", horizon=1):
    row = MEAN[(MEAN.price == price) & (MEAN.horizon == horizon) & (MEAN.model == model) & (MEAN.year == year)]
    return 100 * float(row.skill.iloc[0])


def validation_skill(model, price="close", horizon=1):
    best = FROZEN["models"][price][model][str(horizon)]["val_nrmse"]
    return 100 * (1 - (best / BASE[price][str(horizon)]["zero"]) ** 2)


def split_timeline():
    bars = data.load_bars(CFG["data_file"])
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4))
    for ax, year in zip(axes.flat, [CFG["tuning_year"]] + YEARS):
        rows, prefix = data.year_slice(bars, year, CFG["warmup_days"])
        days = np.arange(len(bars["Close"][rows]) - prefix)[::1440] / 1440
        ax.plot(days, bars["Close"][rows][prefix::1440] / 1000, color="black", lw=0.8)
        if year == CFG["tuning_year"]:
            y = ex.Year(CFG, year)
            edges = [m / 1440 for m, _ in ex.tuning_blocks(CFG, y)] + [ex.tuning_blocks(CFG, y)[-1][1] / 1440]
            ax.axvspan(edges[0], edges[1], color=COLORS[0], alpha=0.15, label="first training block")
            for i, (a, b) in enumerate(zip(edges[1:-1], edges[2:])):
                ax.axvspan(a, b, color=COLORS[1], alpha=0.12 if i % 2 else 0.25,
                           label="validation blocks" if i == 0 else None)
            ax.set_title(f"{year} (tuning)")
        else:
            cut = CFG["train_minutes"] / 1440
            ax.axvspan(0, cut, color=COLORS[0], alpha=0.15, label="training")
            ax.axvspan(cut, days[-1] + 1, color=COLORS[2], alpha=0.2, label="test")
            ax.set_title(f"{year} (test)")
        ax.set_xlim(0, days[-1] + 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Close (thousand USD)")
    for ax in axes[1]:
        ax.set_xlabel("Day of year")
    axes[0, 0].legend(frameon=False, loc="upper left")
    axes[0, 1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "data_splits")


def feature_effect():
    periods = [("2016 validation", validation_skill)] + [(str(y), lambda m, y=y: skill(m, y)) for y in YEARS]
    effects = np.zeros((6, len(periods)))
    for p, (_, value) in enumerate(periods):
        for f in range(1, 7):
            diffs = [value(key("esn", tuple(sorted(s + (f,))))) - value(key("esn", s))
                     for s in ex.ALL_SETS if f not in s]
            effects[f - 1, p] = np.mean(diffs)
    fig, ax = plt.subplots(figsize=(6.5, 3))
    width = 0.2
    for p, (label, _) in enumerate(periods):
        ax.barh(np.arange(6) + (p - 1.5) * width, effects[:, p], height=width, color=COLORS[p], label=label)
    ax.set_yticks(np.arange(6), LABELS[1:])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Mean change in skill from adding the feature (percentage points)")
    ax.legend(frameon=False)
    save(fig, "feature_effect")
    pd.DataFrame(effects, index=features.NAMES[1:], columns=[p for p, _ in periods]).to_csv(
        ROOT / "results/feature_effect.csv")


def ablation_grid():
    rows = [(), (1,), (2,), (6,), (1, 2), (1, 6), (2, 6), (1, 2, 6)]
    cols = [(), (3,), (4,), (5,), (3, 4), (3, 5), (4, 5), (3, 4, 5)]
    short = {1: "diff", 2: "vol", 6: "en", 3: "max", 4: "med", 5: "min"}
    periods = [("2016 validation", validation_skill)] + [(f"{y} test", lambda m, y=y: skill(m, y)) for y in YEARS]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6))
    for ax, (label, value) in zip(axes.flat, periods):
        grid = np.array([[value(key("esn", tuple(sorted((0,) + r + c)))) for c in cols] for r in rows])
        limit = np.abs(grid).max()
        ax.imshow(grid, cmap="RdBu", vmin=-limit, vmax=limit)
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(grid[i, j]) > 0.65 * limit else "black")
        def names(group):
            return ["+".join(short[g] for g in s) or "none" for s in group]

        ax.set_xticks(range(8), names(cols), rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(8), names(rows), fontsize=6)
        ax.set_title(label)
    fig.tight_layout()
    save(fig, "ablation_grid")


def hypothesis_intervals():
    tests = json.loads((ROOT / "results/statistics.json").read_text())["hypothesis_tests"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.2), sharey=True)
    for ax, name, title in zip(axes, ["H1", "H2"],
                               ["H1: selected set against price only", "H2: ESN against linear ridge"]):
        for i, r in enumerate([t for t in tests if t["hypothesis"] == name]):
            for offset, block, color, label in [(-0.12, 1440, COLORS[0], "1 day blocks"),
                                                (0.12, 10080, COLORS[1], "7 day blocks")]:
                b = r[f"block_{block}"]
                ax.errorbar(100 * b["mean"], i + offset,
                            xerr=[[100 * (b["mean"] - b["low"])], [100 * (b["high"] - b["mean"])]],
                            fmt="o", color=color, ms=3, capsize=2, label=label if i == 0 else None)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Change in MSE (%)")
    axes[0].set_yticks(range(3), YEARS)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "hypothesis_intervals")


def pca_figure():
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3))
    ks = np.arange(1, 7)
    for ax, year in zip(axes, YEARS):
        for price, color, label in [(1, COLORS[0], "price and k components"), (0, COLORS[1], "k components only")]:
            ax.plot(ks, [skill(f"esn|pca|{k},{price}", year) for k in ks], "o-", color=color, ms=3, label=label)
        ax.axhline(skill(key("esn", ex.ALL_SEVEN), year), color="black", ls="--", lw=0.8, label="seven inputs")
        ax.axhline(skill(key("esn", ex.PRICE_ONLY), year), color="gray", ls=":", lw=1, label="price only")
        variance = np.cumsum(SUMMARY["pca_explained_variance"][str(year)])
        ax.set_xticks(ks, [f"{k}\n{min(99, round(100 * variance[k - 1]))}" for k in ks], fontsize=7)
        ax.set_title(str(year))
        ax.set_xlabel("k / variance retained (%)")
    axes[0].set_ylabel("Skill against zero forecast (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "pca")


def horizon_figure():
    horizons = CFG["horizons"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=True)
    for ax, year in zip(axes, YEARS):
        series = {
            "ESN, price only": [skill(key("esn", ex.PRICE_ONLY), year, horizon=h) for h in horizons],
            "ESN, selected set": [skill(key("esn", tuple(FROZEN["selected_set"][str(h)])), year, horizon=h)
                                  for h in horizons],
            "ESN, seven inputs": [skill(key("esn", ex.ALL_SEVEN), year, horizon=h) for h in horizons],
            "Linear, price only": [skill(key(f"lin{ex.linear_lag(CFG, FROZEN, ex.PRICE_ONLY, h)}", ex.PRICE_ONLY),
                                         year, horizon=h) for h in horizons],
        }
        for (label, values), color in zip(series.items(), COLORS):
            ax.plot(range(4), values, "o-", color=color, ms=3, label=label)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(4), horizons)
        ax.set_title(str(year))
        ax.set_xlabel("Horizon (minutes)")
    axes[0].set_ylabel("Skill against zero forecast (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "horizons")


def averaging_figure():
    autocorrelation = {}
    for kind in ("close", "typical"):
        for year in YEARS:
            y = ex.Year(CFG, year, kind)
            r = y.x[y.row(CFG["train_minutes"]):, 1]
            autocorrelation[f"{kind}_{year}"] = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    (ROOT / "results/test_autocorrelation.json").write_text(json.dumps(autocorrelation, indent=1) + "\n")
    fig, ax = plt.subplots(figsize=(4.5, 3))
    offsets = {("close", 2019): (6, 2), ("close", 2022): (4, -10), ("close", 2025): (-28, 6),
               ("typical", 2019): (6, -4), ("typical", 2022): (6, -4), ("typical", 2025): (-28, 2)}
    for kind, color, marker, label in [("close", COLORS[0], "o", "Close"),
                                       ("typical", COLORS[1], "s", "(High + Low + Close) / 3")]:
        rho = [autocorrelation[f"{kind}_{y}"] for y in YEARS]
        value = [skill(key("esn", ex.PRICE_ONLY), y, price=kind) for y in YEARS]
        ax.scatter(rho, value, color=color, marker=marker, label=label)
        for y, a, b in zip(YEARS, rho, value):
            ax.annotate(str(y), (a, b), textcoords="offset points", xytext=offsets[(kind, y)], fontsize=7)
    grid = np.linspace(-0.2, 0.32, 200)
    ax.plot(grid, 100 * grid ** 2, color="gray", ls="--", lw=0.8, label=r"$100\,\rho_1^2$")
    ax.set_xlabel(r"Lag 1 autocorrelation of one-minute returns, test period ($\rho_1$)")
    ax.set_ylabel("ESN skill, price only (%)")
    ax.legend(frameon=False)
    save(fig, "price_averaging")


def sensitivity_figure():
    configs = FROZEN["reservoir_configs"]
    t = TUNING[(TUNING.price == "close") & (TUNING.horizon == 1) & (TUNING.leak == CFG["leak"])]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3), sharey=True)
    zero = BASE["close"]["1"]["zero"]
    for columns, color, label in [(ex.PRICE_ONLY, COLORS[0], "price only"),
                                  (ex.ALL_SEVEN, COLORS[1], "seven inputs")]:
        g = t[t.model == key("esn", columns)].groupby("config").val_nrmse.min()
        value = 100 * (1 - (g.values / zero) ** 2)
        for ax, name in zip(axes, ["spectral_radius", "input_scaling", "bias_scaling"]):
            ax.scatter([configs[int(c)][name] for c in g.index], value, s=10, color=color, label=label)
    axes[1].set_xscale("log")
    for ax, name in zip(axes, ["Spectral radius", "Input scaling", "Bias scaling"]):
        ax.set_xlabel(name)
    axes[0].set_ylabel("Validation skill 2016 (%)")
    axes[2].legend(frameon=False)
    fig.tight_layout()
    save(fig, "sensitivity")


def example_window(minutes=240):
    """First minutes of the first test segment, fixed before looking at the forecasts."""
    year = YEARS[0]
    with np.load(ROOT / f"results/predictions/{year}_close.npz") as z:
        k = CFG["horizons"].index(1)
        mean, std = z["target_mean"][k], z["target_std"][k]
        target = z["target"][:minutes, k] * std + mean
        columns = tuple(FROZEN["selected_set"]["1"])
        pred = z[f"{key('esn', columns)}|h1"][:, :minutes].mean(axis=0) * std + mean
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 3.2), sharex=True)
    t = np.arange(minutes)
    axes[0].plot(t, 1e4 * target, color="black", lw=0.7, label="observed")
    axes[0].plot(t, 1e4 * pred, color=COLORS[1], lw=0.9, label="ESN forecast")
    axes[0].set_ylabel("Return (basis points)")
    axes[0].legend(frameon=False, ncol=2)
    axes[1].plot(t, 1e4 * pred, color=COLORS[1], lw=0.9)
    axes[1].set_ylabel("Forecast only")
    axes[1].set_xlabel(f"Minute of the {year} test period")
    fig.tight_layout()
    save(fig, "example_window")


def main():
    split_timeline()
    feature_effect()
    ablation_grid()
    hypothesis_intervals()
    pca_figure()
    horizon_figure()
    averaging_figure()
    sensitivity_figure()
    example_window()
    print("figures written to", ROOT / "figures")


if __name__ == "__main__":
    main()
