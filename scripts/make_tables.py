"""LaTeX tables and number macros of the paper, generated from saved results."""
import json

import numpy as np
import pandas as pd

from esnbtc import data, experiment as ex

CFG = ex.load_config()
ROOT = data.ROOT
OUT = ROOT / ("manuscript/generated" if (ROOT / "manuscript").is_dir() else "results/tables")
FROZEN = json.loads((ROOT / "configs/selected.json").read_text())
SUMMARY = json.loads((ROOT / "results/test_summary.json").read_text())
STATS = json.loads((ROOT / "results/statistics.json").read_text())
EFF = json.loads((ROOT / "results/efficiency.json").read_text())
AUTO = json.loads((ROOT / "results/test_autocorrelation.json").read_text())
SCORES = pd.concat([pd.read_csv(ROOT / "results/test_scores.csv"),
                    pd.read_csv(ROOT / "results/added_raw_return_scores.csv")], ignore_index=True)
ADDED = json.loads((ROOT / "results/added_checks.json").read_text())
WALK = pd.read_csv(ROOT / "results/added_random_walk.csv")
MEAN = SCORES.groupby(["price", "horizon", "model", "year"])[
    ["nrmse", "skill", "mae", "direction", "skill_traded"]].mean()
TUNING = pd.read_csv(ROOT / "results/tuning_all.csv.gz")
BASE = json.loads((ROOT / "results/tuning_baselines.json").read_text())
YEARS = CFG["test_years"]


key = ex.set_key
SELECTED = tuple(FROZEN["selected_set"]["1"])
LAG = ex.linear_lag(CFG, FROZEN, ex.PRICE_ONLY, 1)

MODELS = [
    ("Zero forecast", "zero"),
    ("Training mean", "training_mean"),
    ("Last return", "last_return"),
    ("Linear, price, 1 lag", key("lin1", ex.PRICE_ONLY)),
    ("Linear, price, 10 lags", key("lin10", ex.PRICE_ONLY)),
    ("Linear, seven inputs, 10 lags", key("lin10", ex.ALL_SEVEN)),
    ("ESN, price only", key("esn", ex.PRICE_ONLY)),
    ("ESN, selected set", key("esn", SELECTED)),
    ("ESN, seven inputs", key("esn", ex.ALL_SEVEN)),
    ("ESN, price and 4 components", "esn|pca|4,1"),
    ("ESN, 4 components only", "esn|pca|4,0"),
]
# added after the test run, marked with a dagger in the tables
RAW = [(r"Linear, raw returns, 1 lag$^{\dagger}$", "lin1|raw"),
       (r"Linear, raw returns, 10 lags$^{\dagger}$", "lin10|raw")]


def with_raw(models):
    """Insert the raw return baselines before the first ESN row."""
    first_esn = next(i for i, (_, model) in enumerate(models) if model.startswith("esn"))
    return models[:first_esn] + RAW + models[first_esn:]


def value(model, year, column, price="close", horizon=1):
    return float(MEAN.loc[(price, horizon, model, year), column])


def num(x, digits=2):
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return f"$-${text[1:]}" if text.startswith("-") else text


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def tabular(name, spec, header, rows):
    write(name, [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *header, r"\midrule", *rows,
                 r"\bottomrule", r"\end{tabular}"])


def year_header(columns):
    top = " & " + " & ".join(rf"\multicolumn{{{len(columns)}}}{{c}}{{{y}}}" for y in YEARS) + r" \\"
    rules = "".join(rf"\cmidrule(lr){{{2 + i * len(columns)}-{1 + (i + 1) * len(columns)}}}"
                    for i in range(len(YEARS)))
    return [top, rules, "Model & " + " & ".join(columns * len(YEARS)) + r" \\"]


def results_table(name, price, models):
    rows = []
    for label, model in models:
        cells = []
        for year in YEARS:
            direction = value(model, year, "direction", price)
            cells += [num(value(model, year, "nrmse", price), 4),
                      num(100 * value(model, year, "skill", price)),
                      "n/a" if np.isnan(direction) else num(100 * direction, 1)]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    tabular(name, "l" + "rrr" * len(YEARS), year_header(["NRMSE", "Skill", "DA"]), rows)


def appendix_table():
    rows = []
    for label, model in with_raw(MODELS):
        cells = []
        for year in YEARS:
            cells += [num(1e4 * value(model, year, "mae"), 3), num(100 * value(model, year, "skill_traded"))]
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    tabular("tab_mae.tex", "l" + "rr" * len(YEARS), year_header(["MAE", "Skill$_t$"]), rows)


def data_table():
    rows = []
    for year, d in SUMMARY["years"].items():
        if int(year) == CFG["tuning_year"]:
            y = ex.Year(CFG, int(year))
            r = y.x[y.prefix:, 1]
            parts = [("tuning", {"minutes": len(r), "std_return": r.std(),
                                 "lag1_autocorrelation": np.corrcoef(r[:-1], r[1:])[0, 1],
                                 "share_without_trades": np.mean(y.x[y.prefix:, 2] == 0)})]
        else:
            parts = [(part, d[part]) for part in ("train", "test")]
        for i, (use, p) in enumerate(parts):
            rows.append(f"{year} & {use} & {p['minutes']:,} & {1e4 * p['std_return']:.1f} & "
                        f"{num(p['lag1_autocorrelation'], 3)} & {100 * p['share_without_trades']:.1f} & "
                        + (f"{d['price_min']:,.0f} to {d['price_max']:,.0f}" if i == 0 else "")
                        + r" \\")
    tabular("tab_data.tex", "llrrrrl",
            [r"Year & Part & Minutes & Std. of return (bp) & $\rho_1$ & No trades (\%) & Close range (USD) \\"], rows)


def settings_table():
    rows = []
    for label, model in [m for m in MODELS if m[1].startswith(("esn", "lin"))]:
        s = FROZEN["models"]["close"][model]["1"]
        if s["config"] is None:
            params = "n/a & n/a & n/a"
        else:
            c = FROZEN["reservoir_configs"][s["config"]]
            params = f"{c['spectral_radius']:.2f} & {c['input_scaling']:.2f} & {c['bias_scaling']:.2f}"
        exponent = int(round(np.log10(s["ridge"])))
        nrmse = s["val_nrmse"]
        rows.append(f"{label} & {params} & $10^{{{exponent}}}$ & {nrmse:.4f} & "
                    f"{num(100 * (1 - (nrmse / BASE['close']['1']['zero']) ** 2))}" + r" \\")
    tabular("tab_settings.tex", "lrrrrrr",
            [r"Model & Spectral radius & Input scaling & Bias scaling & $\alpha$ & NRMSE & Skill \\"], rows)


def tests_table():
    rows = []
    for name in ("H1", "H2"):
        for r in [t for t in STATS["hypothesis_tests"] if t["hypothesis"] == name]:
            a, b = r["block_1440"], r["block_10080"]
            rows.append(f"{name} & {r['year']} & {num(100 * a['mean'])} & "
                        f"[{num(100 * a['low'])}, {num(100 * a['high'])}] & {p_value(a['p_holm'])} & "
                        f"[{num(100 * b['low'])}, {num(100 * b['high'])}] & {p_value(b['p_holm'])}" + r" \\")
    tabular("tab_tests.tex", "llrrrrr",
            [r" & & Change in & \multicolumn{2}{c}{1 day blocks} & \multicolumn{2}{c}{7 day blocks} \\",
             r"Test & Year & MSE (\%) & 95\% interval & $p$ (Holm) & 95\% interval & $p$ (Holm) \\"], rows)


def p_value(p):
    return f"{p:.3f}" if p < 0.995 else "1.000"


def efficiency_table():
    rows = []
    for label, m in EFF["models"].items():
        rows.append(f"{label} & {m['inputs']} & {m['trained_weights']} & {m['train_seconds']:.2f} & "
                    f"{m['step_microseconds']:.1f} & {m['model_kib']:.1f}" + r" \\")
    tabular("tab_efficiency.tex", "lrrrrr",
            [r"Model & Inputs & Trained weights & Training (s) & One step ($\mu$s) & Size (KiB) \\"], rows)


def posthoc_table():
    t = pd.read_csv(ROOT / "results/posthoc_input_scaling.csv")
    names = {"profile+volume": "price and volume", "profile+fft_max": "price and FFT max",
             "profile+fft_median": "price and FFT median", "profile+fft_min": "price and FFT min",
             "profile+energy": "price and energy"}
    scalings = sorted(t.other_scaling.unique())
    rows = []
    for inputs, group in t.groupby("inputs", sort=False):
        cells = [num(v) for v in group.sort_values("other_scaling").minus_price_only]
        rows.append(f"{names.get(inputs, 'seven inputs')} & " + " & ".join(cells) + r" \\")
    tabular("tab_posthoc.tex", "l" + "r" * len(scalings),
            ["Inputs & " + " & ".join(f"{s:g}" for s in scalings) + r" \\"], rows)


def random_walk_table():
    rows = []
    for trades, group in WALK.groupby("trades"):
        cells = []
        for price in ("close", "typical"):
            r = group[group.price == price].iloc[0]
            cells += [num(r.lag1_autocorrelation, 3), num(100 * r.skill_ar10), num(100 * r.skill_esn)]
        rows.append(f"{trades} & " + " & ".join(cells) + r" \\")
    tabular("tab_random_walk.tex", "r" + "rrr" * 2,
            [r" & \multicolumn{3}{c}{Close} & \multicolumn{3}{c}{(High + Low + Close)/3} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Trades per minute & $\rho_1$ & AR(10) & ESN & $\rho_1$ & AR(10) & ESN \\"], rows)


def horizon_table():
    rows = []
    for h in CFG["horizons"]:
        chosen = tuple(FROZEN["selected_set"][str(h)])
        lag = ex.linear_lag(CFG, FROZEN, ex.PRICE_ONLY, h)
        for label, model in [("Linear, price", key(f"lin{lag}", ex.PRICE_ONLY)),
                             ("ESN, price only", key("esn", ex.PRICE_ONLY)),
                             ("ESN, selected set", key("esn", chosen)),
                             ("ESN, seven inputs", key("esn", ex.ALL_SEVEN))]:
            cells = []
            for year in YEARS:
                cells += [num(value(model, year, "nrmse", horizon=h), 4),
                          num(100 * value(model, year, "skill", horizon=h))]
            rows.append(f"{h} & {label} & " + " & ".join(cells) + r" \\")
        if h != CFG["horizons"][-1]:
            rows.append(r"\addlinespace")
    header = year_header(["NRMSE", "Skill"])
    top = "& " + header[0]
    rules = "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(YEARS)))
    tabular("tab_horizons.tex", "rl" + "rr" * len(YEARS),
            [top, rules, "$h$ & Model & " + " & ".join(["NRMSE", "Skill"] * len(YEARS)) + r" \\"], rows)


def macros():
    out = {}
    words = {2019: "A", 2022: "B", 2025: "C"}
    price_only, selected = key("esn", ex.PRICE_ONLY), key("esn", SELECTED)
    seven, linear = key("esn", ex.ALL_SEVEN), key(f"lin{LAG}", ex.PRICE_ONLY)
    for year in YEARS:
        y = words[year]
        for tag, model in [("Price", price_only), ("Sel", selected), ("Seven", seven), ("Lin", linear)]:
            out[f"skill{tag}{y}"] = num(100 * value(model, year, "skill"))
            out[f"da{tag}{y}"] = num(100 * value(model, year, "direction"), 1)
        out[f"skillTyp{y}"] = num(100 * value(price_only, year, "skill", "typical"))
        out[f"skillTypLin{y}"] = num(100 * value(key(f"lin{LAG}", ex.PRICE_ONLY), year, "skill", "typical"))
        out[f"rhoClose{y}"] = num(AUTO[f"close_{year}"], 2)
        out[f"rhoTyp{y}"] = num(AUTO[f"typical_{year}"], 2)
    for r in STATS["hypothesis_tests"]:
        tag = ("Hone" if r["hypothesis"] == "H1" else "Htwo") + words[r["year"]]
        b = r["block_1440"]
        out[f"{tag}Change"] = num(100 * abs(b["mean"]))
        out[f"{tag}Low"] = num(100 * b["low"])
        out[f"{tag}High"] = num(100 * b["high"])
        out[f"{tag}P"] = p_value(b["p_holm"])
    t = pd.read_csv(ROOT / "results/posthoc_input_scaling.csv")
    out["posthocMax"] = num(t.minus_price_only.max())
    for tag, h in [("Five", 5), ("Sixty", 60)]:
        out[f"skillPrice{tag}A"] = num(100 * value(price_only, 2019, "skill", horizon=h))
    out["skillSelSixtyB"] = num(100 * value(
        key("esn", tuple(FROZEN["selected_set"]["60"])), 2022, "skill", horizon=60))
    out["pcaFourA"] = num(100 * value("esn|pca|4,1", 2019, "skill"))
    out["pcaOneA"] = num(100 * value("esn|pca|1,0", 2019, "skill"))
    out["pcaMinB"] = num(100 * min(value(f"esn|pca|{k},{p}", 2022, "skill")
                                    for k in range(3, 6) for p in (0, 1)))
    out["pcaVarFour"] = num(100 * min(np.sum(v[:4]) for v in SUMMARY["pca_explained_variance"].values()), 0)
    effects = pd.read_csv(ROOT / "results/feature_effect.csv", index_col=0)
    out["effectMax"] = num(effects.abs().to_numpy().max())
    leak = TUNING[(TUNING.model == price_only) & (TUNING.horizon == 1) & (TUNING.price == "close")
                  & (TUNING.leak != CFG["leak"])]
    base = FROZEN["models"]["close"][price_only]["1"]["val_nrmse"]
    out["leakGain"] = num(100 * (base ** 2 - leak.val_nrmse.min() ** 2) / BASE["close"]["1"]["zero"] ** 2)
    out["valSkillPrice"] = num(100 * (1 - (base / BASE["close"]["1"]["zero"]) ** 2), 1)
    c = STATS["concentration"]["H1_2019"]
    out["topShare"] = num(100 * c["share_of_top_minutes"], 0)
    out["topRemoved"] = num(100 * abs(c["change_without_top_minutes"]))
    out["looMin"] = num(100 * abs(c["leave_one_day_out_max"]))
    out["looMax"] = num(100 * abs(c["leave_one_day_out_min"]))
    later = SCORES[(SCORES.price == "close") & (SCORES.horizon == 1) & SCORES.year.isin([2022, 2025])
                   & SCORES.model.str.startswith(("esn", "lin"))]
    out["gainMaxLater"] = num(100 * later.groupby(["model", "year"]).skill.mean().max())
    seed_sd = SCORES[(SCORES.price == "close") & (SCORES.horizon == 1) & SCORES.model.isin(
        [price_only, selected, seven])].groupby(["model", "year"]).nrmse.std()
    out["seedSd"] = num(seed_sd.max(), 4)
    out["fftSeconds"] = num(EFF["preprocessing_seconds"]["fft_statistics"], 1)
    out["fftStep"] = num(EFF["fft_statistics_step_microseconds"], 0)
    out["esnTrain"] = num(EFF["models"]["ESN, price only"]["train_seconds"], 2)
    out["esnStep"] = num(EFF["models"]["ESN, price only"]["step_microseconds"], 1)
    out["linTrain"] = num(EFF["models"]["Linear, price only, 10 lags"]["train_seconds"], 3)
    for year in YEARS:
        out[f"skillRaw{words[year]}"] = num(100 * value("lin1|raw", year, "skill"))
    versus = ADDED["esn_price_only_against_raw_ar"]["2019_1"]
    out["rawChange"] = num(100 * abs(versus["mean"]))
    out["rawLow"] = num(100 * versus["low"])
    out["rawHigh"] = num(100 * versus["high"])
    typical, close = WALK[WALK.price == "typical"], WALK[WALK.price == "close"]
    out["rwRhoMin"] = num(typical.lag1_autocorrelation.min())
    out["rwRhoMax"] = num(typical.lag1_autocorrelation.max())
    out["rwSkillMin"] = num(100 * typical.skill_esn.min(), 1)
    out["rwSkillMax"] = num(100 * typical.skill_esn.max(), 1)
    out["rwCloseMax"] = num(100 * close[["skill_esn", "skill_ar10"]].abs().to_numpy().max())
    write("numbers.tex", [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in out.items()])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data_table()
    settings_table()
    results_table("tab_results.tex", "close", with_raw(MODELS))
    results_table("tab_typical.tex", "typical",
                  [m for m in MODELS if not m[1].startswith("esn|pca") and m[0] != "Training mean"])
    tests_table()
    efficiency_table()
    appendix_table()
    posthoc_table()
    horizon_table()
    random_walk_table()
    macros()
    print((OUT / "numbers.tex").read_text())


if __name__ == "__main__":
    main()
