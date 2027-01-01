"""Exploratory, 2016 validation only, added after the test run.

The protocol uses one input scaling for all inputs. Here the price inputs keep the
scaling of the best price-only setting and the other inputs get their own.
"""
import esnbtc.threads  # noqa: F401  isort: skip

import numpy as np
import pandas as pd

from esnbtc import data, experiment as ex

CFG = ex.load_config()
SCALINGS = [0.01, 0.03, 0.1, 0.3, 1.0]


def main():
    frozen = ex.load_selected()
    year, blocks, x, y, _ = ex.tuning_data("close")
    target_var = ex.validation_targets("close")[2].var(axis=0)
    price_only = frozen["models"]["close"][ex.set_key("esn", ex.PRICE_ONLY)]["1"]
    params = dict(frozen["reservoir_configs"][price_only["config"]])
    price_scaling = params["input_scaling"]
    rows = []
    for columns in [(0, 2), (0, 3), (0, 4), (0, 5), (0, 6), ex.ALL_SEVEN]:
        for other in SCALINGS:
            params["input_scaling"] = np.array([price_scaling if c < 2 else other for c in columns])
            model = ex.EsnModel(("set", columns), CFG["tuning_reservoir_seed"], params, CFG["units"])
            sse, grams = ex.validate(model, x[:, list(columns)], y, year, blocks, CFG["ridge"])
            n = sum(g.n for g in grams[1:])
            nrmse = np.sqrt(sse.sum(axis=1)[:, 0].min() / n / target_var[0])
            rows.append({"inputs": ex.set_name(columns), "other_scaling": other,
                         "skill_percent": 100 * (1 - nrmse ** 2)})
    reference = 100 * (1 - price_only["val_nrmse"] ** 2)
    table = pd.DataFrame(rows)
    table["minus_price_only"] = table.skill_percent - reference
    table.to_csv(data.ROOT / "results/posthoc_input_scaling.csv", index=False)
    print("price only", round(reference, 3), "price scaling", round(price_scaling, 3))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
