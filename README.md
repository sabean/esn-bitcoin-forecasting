# Effects of Input Feature Selection on Bitcoin Price Forecasting Using Echo State Networks

This repository contains the code and results of my study on how different selections of inputs affect the accuracy of an Echo State Network (ESN) that predicts the one-minute return of the Bitcoin price on Bitstamp. It grew out of my bachelor thesis at Jacobs University. All experiments here were carried out again.

## Main results

Reduction of the squared error against predicting "no change", one minute ahead, ESN with the price as only input:

| Price that is predicted | 2019 | 2022 | 2025 |
|---|---|---|---|
| Close | 3.0% | none | none |
| (High + Low + Close) / 3 | 3.1% | 4.6% | 9.9% |

- Adding more inputs changed the results very little.
- In 2022 and 2025, the apparent gain with the averaged price comes with the autocorrelation that averaging creates.
- A simulated random walk shows the same effect: no gain on its closing price, and an apparent gain of 4% to 12% on the average, although there is nothing to predict.
- Linear ridge regression, on the price input or on the raw returns, reached about half of the ESN gain in 2019.

<img src="figures/price_averaging.png" alt="ESN skill against lag 1 autocorrelation for both price definitions" width="480">

This is research on forecasting accuracy. It is not trading or investment advice, and transaction costs are not considered.

## Setup

Python 3.11 or newer.

```
python3 -m venv .venv
source .venv/bin/activate
make install
make test
```

## Reproduce

```
make data        # download the Bitstamp data from Kaggle (about 115 MB)
make tune        # select all settings on 2016, 10 to 20 minutes on 8 processes
make evaluate    # test years 2019, 2022 and 2025 and the added checks, about 15 minutes
make figures
make tables
```

The times are from an Apple M2 Pro. Change `workers` in `configs/protocol.json` to match your machine. Derived files take about 1 GB.

`make extras` runs the exploratory input scaling check and the timing benchmark.

The data is Kaggle [Bitcoin Historical Data](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data) by mczielinski (Zielak), version 827, under CC BY-SA 4.0. It is not included here. `make data` checks that the rows used in the study are unchanged.

## Layout

| Path | Content |
|---|---|
| `src/esnbtc/data.py` | download, checks and loading of the minute bars |
| `src/esnbtc/features.py` | the seven inputs, each using data up to the current minute only, and PCA |
| `src/esnbtc/reservoir.py` | Echo State Network reservoir |
| `src/esnbtc/readout.py` | ridge readout from accumulated cross products |
| `src/esnbtc/metrics.py` | NRMSE, skill, directional accuracy, block bootstrap, Holm correction |
| `src/esnbtc/experiment.py` | steps shared by the scripts |
| `src/esnbtc/simulate.py` | random walk bars for the averaging check |
| `scripts/` | tuning, testing, statistics, figures and tables |
| `tests/` | unit tests, including one that fails if forecasts are shifted by one step |
| `configs/` | protocol settings and the settings selected on 2016 |
| `results/` | scores and statistics of the reported run |
| `figures/` | figures as PDF and PNG |

## Method in short

- The target is the log return of the next 1, 5, 15 or 60 minutes.
- Settings are selected on 2016 with blocks in time order, and every input set gets the same random search.
- The test years were run with the frozen settings. The linear readout is fitted on the first 400,000 minutes of each year and evaluated on the rest.
- Two hypotheses were fixed before testing and are checked with a paired moving block bootstrap.
- Autoregression on the raw returns and the random walk were added after the test run.

## Citation

See [CITATION.cff](CITATION.cff). The article is in preparation.

The code was written with the help of an AI assistant. I am responsible for its content.

## Licence

Code: MIT, see [LICENSE](LICENSE). Data: CC BY-SA 4.0 by the provider.
