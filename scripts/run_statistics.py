"""Tests of H1 and H2 from the saved test predictions, and how concentrated the differences are."""
import json

import numpy as np

from esnbtc import data, experiment as ex, metrics

CFG = ex.load_config()
FROZEN = ex.load_selected()


def errors(year):
    """Per minute squared errors at one minute, averaged over seeds, standardized units."""
    price, selected = ex.PRICE_ONLY, tuple(FROZEN["selected_set"]["1"])
    lag = ex.linear_lag(CFG, FROZEN, price, 1)
    with np.load(data.ROOT / f"results/predictions/{year}_close.npz") as z:
        target = z["target"][:, CFG["horizons"].index(1)].astype(float)

        def squared(name):
            return np.mean((target - z[f"{name}|h1"].astype(float)) ** 2, axis=0)

        pairs = {"H1": (squared(ex.set_key("esn", selected)), squared(ex.set_key("esn", price))),
                 "H2": (squared(ex.set_key("esn", price)), squared(ex.set_key(f"lin{lag}", price)))}
        return pairs, z["timestamp"]


def concentration(model, reference, timestamp, top=10):
    """Exploratory: the change without the largest minutes, and leaving out one day at a time."""
    diff = model - reference
    largest = np.argsort(np.abs(diff))[-top:]
    _, day = np.unique(timestamp // 86400, return_inverse=True)
    diff_by_day, ref_by_day = np.bincount(day, diff), np.bincount(day, reference)
    leave_one_out = (diff.sum() - diff_by_day) / (reference.sum() - ref_by_day)
    keep = np.ones(len(diff), bool)
    keep[largest] = False
    return {"share_of_top_minutes": float(diff[largest].sum() / diff.sum()),
            "change_without_top_minutes": float(diff[keep].sum() / reference[keep].sum()),
            "leave_one_day_out_min": float(leave_one_out.min()),
            "leave_one_day_out_max": float(leave_one_out.max())}


def main():
    boot = CFG["bootstrap"]
    out, extra = [], {}
    for year in CFG["test_years"]:
        pairs, timestamp = errors(year)
        for name, (model, reference) in pairs.items():
            result = {"hypothesis": name, "year": year,
                      "mse_model": float(model.mean()), "mse_reference": float(reference.mean())}
            for block in boot["blocks"]:
                result[f"block_{block}"] = metrics.block_bootstrap(
                    model, reference, block, boot["resamples"], np.random.default_rng(boot["seed"]))
            out.append(result)
            extra[f"{name}_{year}"] = concentration(model, reference, timestamp)
    out.sort(key=lambda r: r["hypothesis"])
    for block in boot["blocks"]:
        adjusted = metrics.holm([r[f"block_{block}"]["p"] for r in out])
        for r, p in zip(out, adjusted):
            r[f"block_{block}"]["p_holm"] = p
    path = data.ROOT / "results/statistics.json"
    path.write_text(json.dumps({"hypothesis_tests": out, "concentration": extra}, indent=1) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
