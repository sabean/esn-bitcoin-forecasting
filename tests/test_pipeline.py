import numpy as np
import pytest

from esnbtc import data, experiment, features, metrics, simulate
from esnbtc.readout import Gram
from esnbtc.reservoir import Reservoir

PARAMS = {"spectral_radius": 0.8, "input_scaling": 0.5, "bias_scaling": 0.2}


def toy_market(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    return price, rng.random(n) * 5


def test_features_do_not_see_the_future():
    price, volume = toy_market()
    before = features.build_features(price, volume, window=64)
    price2, volume2 = price.copy(), volume.copy()
    price2[2000:] *= 1.5
    volume2[2000:] += 3
    after = features.build_features(price2, volume2, window=64)
    np.testing.assert_allclose(after[:2000], before[:2000])
    assert not np.allclose(after[2000:], before[2000:])


def test_features_match_direct_computation():
    price, volume = toy_market(300)
    x = features.build_features(price, volume, window=64)
    r = features.log_returns(price)
    t = 200
    window = r[t - 63:t + 1]
    db = 20 * np.log10(2 / 64 * np.abs(np.fft.rfft(window))[1:32])
    np.testing.assert_allclose(x[t, 3:6], [db.max(), np.median(db), db.min()])
    np.testing.assert_allclose(x[t, 6], np.log10(np.mean(window ** 2) + features.FLOOR))
    np.testing.assert_allclose(x[t, 0], 0.7 * r[t] + 0.3 * x[t - 1, 0])


def test_targets_are_future_log_returns():
    y = features.targets(np.array([1.0, 2.0, 8.0]), [1, 2])
    np.testing.assert_allclose(y[0], [np.log(2), np.log(8)])
    assert np.isnan(y[2]).all() and np.isnan(y[1, 1])


def test_scaler_and_pca_use_training_rows_only():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 7))
    changed = x.copy()
    changed[300:] = 100 + rng.normal(size=(200, 7))
    for sample in (x, changed):
        assert np.allclose(features.Scaler(sample[:300]).mean, x[:300].mean(axis=0))
    np.testing.assert_allclose(features.PCA(x[:300]).components, features.PCA(changed[:300]).components)


def test_reservoir_is_deterministic_and_chunk_invariant():
    u = np.random.default_rng(2).normal(size=(500, 3))
    a = Reservoir(5, 50, [0, 2, 4], **PARAMS)
    b = Reservoir(5, 50, [0, 2, 4], **PARAMS)
    whole = a.states(u)
    parts = np.vstack([b.states(u[:123]), b.states(u[123:])])
    np.testing.assert_array_equal(whole, parts)
    x = np.zeros(50)
    for row in u[:20]:
        x = np.tanh(b.w @ x + b.win @ row + b.b)
    np.testing.assert_allclose(whole[19], x)
    assert np.max(np.abs(np.linalg.eigvals(a.w))) == pytest.approx(0.8)
    a.reset()
    np.testing.assert_array_equal(a.states(u), whole)


def test_reservoir_rejects_missing_values():
    u = np.zeros((10, 1))
    u[3] = np.nan
    with pytest.raises(ValueError):
        Reservoir(0, 10, [0], **PARAMS).states(u)


def test_ridge_follows_thesis_eq5_and_sse_is_exact():
    rng = np.random.default_rng(3)
    z, y = rng.normal(size=(400, 6)), rng.normal(size=(400, 2))
    gram = Gram(6, 2).add(z[:150], y[:150]) + Gram(6, 2).add(z[150:], y[150:])
    w = gram.ridge(0.1)
    expected = np.linalg.solve(z.T @ z / 400 + 0.1 * np.eye(6), z.T @ y / 400)
    np.testing.assert_allclose(w, expected)
    np.testing.assert_allclose(gram.sse(w), ((y - z @ w) ** 2).sum(axis=0))


def test_linear_model_lags_carry_over_chunks():
    u = np.arange(12.0).reshape(6, 2)
    model = experiment.LinearModel(2, 3)
    z = np.vstack([model.extended(u[:2]), model.extended(u[2:])])
    np.testing.assert_array_equal(z[5], np.concatenate([u[5], u[4], u[3]]))


def make_year(u, y, prefix=100):
    return experiment.Year.from_arrays(u, y, prefix=prefix, first=0, purge=5)


def test_pipeline_aligns_forecast_with_next_value():
    """s(n+1) = 1 - 1.4 s(n)^2 + 0.3 s(n-1) (Henon map) is learnable only with correct alignment."""
    s = np.zeros(6000)
    for n in range(1, 5999):
        s[n + 1] = 1 - 1.4 * s[n] ** 2 + 0.3 * s[n - 1]
    u, y = s[:-1, None], s[1:, None]
    year = make_year(u, y)
    model = experiment.EsnModel(("set", (0,)), 0, PARAMS, 100)
    experiment.warm_up(model, u, year, 0)
    gram = experiment.segment_gram(model, u, y, year, 0, 4000)
    pred = experiment.predict(model, u, gram.ridge(1e-9), year, 4000, year.length)
    rows = slice(year.row(4000), year.row(year.length - year.purge))
    assert metrics.nrmse(y[rows, 0], pred[:, 0]) < 0.05
    assert metrics.nrmse(u[rows, 0], pred[:, 0]) > 0.5


def test_predictions_cover_the_purged_range_exactly():
    u = np.random.default_rng(4).normal(size=(1100, 1))
    year = make_year(u, u)
    model = experiment.LinearModel(1, 1)
    gram = experiment.segment_gram(model, u, u, year, 0, 600)
    assert gram.n == 595
    pred = experiment.predict(model, u, np.ones((1, 1)), year, 600, 1000)
    np.testing.assert_allclose(pred, u[700:1095])


def test_metrics_by_hand():
    y = np.array([1.0, -1.0, 0.0, 2.0])
    pred = np.array([0.5, 1.0, 1.0, 1.0])
    assert metrics.nrmse(y, pred) == pytest.approx(np.sqrt(np.mean((y - pred) ** 2) / np.var(y)))
    assert metrics.skill(y, y, np.zeros(4)) == 1
    assert metrics.directional_accuracy(y, pred) == pytest.approx(2 / 3)
    assert metrics.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_block_bootstrap_detects_a_shift():
    rng = np.random.default_rng(5)
    reference = rng.chisquare(1, size=20500)
    noise = rng.normal(0, 0.1, size=20500)
    none = metrics.block_bootstrap(reference + noise - noise.mean(), reference, 1000, 500, rng)
    worse = metrics.block_bootstrap(1.1 * reference, reference, 1000, 500, rng)
    assert none["p"] > 0.5 and none["low"] < 0 < none["high"]
    assert worse["p"] < 0.01
    # a fixed ratio has no sampling spread when both series are resampled together
    np.testing.assert_allclose([worse["mean"], worse["low"], worse["high"]], 0.1)


def test_sixty_four_input_sets_contain_the_price():
    assert len(experiment.ALL_SETS) == 64 == len(set(experiment.ALL_SETS))
    assert all(s[0] == 0 for s in experiment.ALL_SETS)


def test_random_walk_is_unpredictable_until_high_low_close_are_averaged():
    bars = simulate.random_walk_bars(100_000, 30, seed=0)
    assert (bars["Low"] <= bars["Close"]).all() and (bars["Close"] <= bars["High"]).all()
    typical = (bars["High"] + bars["Low"] + bars["Close"]) / 3
    rho = {}
    for name, price in (("close", bars["Close"]), ("typical", typical)):
        r = features.log_returns(price)[1:]
        rho[name] = np.corrcoef(r[:-1], r[1:])[0, 1]
    assert abs(rho["close"]) < 0.02 and rho["typical"] > 0.2


def test_fingerprint_changes_only_with_rows_in_range():
    bars = {c: np.arange(10.0) for c in data.COLUMNS}
    bars["Timestamp"] = data.epoch("2020-01-01") + 86400 * np.arange(10)
    before = data.fingerprint(bars, "2020-01-03", "2020-01-06")
    bars["Close"] = bars["Close"].copy()
    bars["Close"][8] = -1
    assert data.fingerprint(bars, "2020-01-03", "2020-01-06") == before
    bars["Close"][3] = -1
    assert data.fingerprint(bars, "2020-01-03", "2020-01-06") != before
