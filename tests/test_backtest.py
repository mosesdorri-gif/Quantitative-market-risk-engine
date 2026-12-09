import numpy as np
import pytest

from riskengine import backtest
from riskengine.config import DEFAULT_WEIGHTS
from riskengine.portfolio import simple_returns


def test_kupiec_known_values():
    flags = np.zeros(250, dtype=bool)
    flags[:5] = True
    stat, p = backtest.kupiec_pof(flags, 0.99)
    assert np.isclose(stat, 1.9568, atol=1e-3)
    assert 0.15 < p < 0.17


def test_kupiec_edge_cases_are_finite():
    for flags in (np.zeros(100, bool), np.ones(100, bool)):
        stat, p = backtest.kupiec_pof(flags, 0.99)
        assert np.isfinite(stat) and 0 <= p <= 1
    assert backtest.kupiec_pof(np.ones(100, bool), 0.99)[1] < 1e-10


def test_christoffersen_detects_clustering():
    spread = np.zeros(500, bool)
    spread[::50] = True
    clustered = np.zeros(500, bool)
    clustered[200:210] = True
    assert backtest.christoffersen_independence(spread)[1] > 0.5
    assert backtest.christoffersen_independence(clustered)[1] < 0.001


def test_conditional_coverage_is_sum_of_parts():
    flags = np.zeros(300, bool)
    flags[[10, 11, 100, 200]] = True
    pof = backtest.kupiec_pof(flags, 0.99)[0]
    ind = backtest.christoffersen_independence(flags)[0]
    assert np.isclose(backtest.christoffersen_conditional_coverage(flags, 0.99)[0], pof + ind)


@pytest.mark.parametrize("count,zone", [(4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")])
def test_traffic_light_matches_basel_zones(count, zone):
    flags = np.zeros(250, bool)
    flags[:count] = True
    assert backtest.traffic_light(flags, 0.99) == (zone, count)


def test_acerbi_szekely_z2_is_zero_mean_under_correct_model():
    rng = np.random.default_rng(3)
    c = 0.975
    from riskengine.es import normal_es_from_moments
    from riskengine.var import normal_var_from_moments

    v, e = normal_var_from_moments(0, 1, c), normal_es_from_moments(0, 1, c)
    stats = [
        backtest.acerbi_szekely_z2(rng.standard_normal(1000), np.full(1000, v), np.full(1000, e), c)
        for _ in range(300)
    ]
    assert abs(np.mean(stats)) < 0.05
    understated = backtest.acerbi_szekely_z2(
        2 * rng.standard_normal(1000), np.full(1000, v), np.full(1000, e), c
    )
    assert understated < -1


def test_rolling_forecasts_use_only_past_data(synthetic_prices):
    returns = simple_returns(synthetic_prices)
    realized, forecasts = backtest.rolling_forecasts(
        returns, DEFAULT_WEIGHTS, window=250, methods=("historical", "normal"), confidence_levels=(0.99,)
    )
    altered = returns.copy()
    altered.iloc[400:] *= 5
    _, altered_forecasts = backtest.rolling_forecasts(
        altered, DEFAULT_WEIGHTS, window=250, methods=("historical", "normal"), confidence_levels=(0.99,)
    )
    first_affected = returns.index[401]
    unchanged = forecasts.loc[: returns.index[400]]
    assert np.allclose(unchanged, altered_forecasts.loc[: returns.index[400]])
    assert not np.allclose(forecasts.loc[first_affected], altered_forecasts.loc[first_affected])


def test_summary_has_every_method(synthetic_prices):
    returns = simple_returns(synthetic_prices)
    realized, forecasts = backtest.rolling_forecasts(returns, DEFAULT_WEIGHTS, n_simulations=2_000)
    summary = backtest.summarize(realized, forecasts)
    assert set(summary["method"]) == set(backtest.METHODS)
    assert len(summary) == len(backtest.METHODS) * 3
    assert summary["es_z2"].notna().all()
    normal_99 = summary.query("method == 'normal' and confidence == 0.99").iloc[0]
    assert normal_99["kupiec_p"] > 0.01
