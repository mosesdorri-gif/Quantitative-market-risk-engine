import numpy as np
import pytest
from scipy import stats

from riskengine import quadrature
from riskengine.es import cornish_fisher_es_from_moments, normal_es_from_moments, student_t_es_from_params


@pytest.mark.parametrize("n", [1, 2, 5, 20, 64])
def test_gauss_legendre_nodes_match_numpy(n):
    nodes, weights = quadrature.gauss_legendre_nodes(n)
    ref_nodes, ref_weights = np.polynomial.legendre.leggauss(n)
    assert np.allclose(nodes, ref_nodes, atol=1e-13)
    assert np.allclose(weights, ref_weights, atol=1e-13)


def test_gauss_legendre_is_exact_for_degree_2n_minus_1():
    f = lambda x: 7 * x**9 - 3 * x**4 + x
    exact = 0.7 * (2**10 - 1) - 0.6 * (2**5 - 1) + 1.5
    assert np.isclose(quadrature.gauss_legendre(f, 1, 2, 5), exact, rtol=1e-12)


def test_simpson_is_exact_for_cubics_and_trapezoid_is_second_order():
    f = lambda x: x**3 - x
    assert np.isclose(quadrature.simpson(f, 0, 2, 2), 2.0)
    errors = [abs(quadrature.trapezoid(np.exp, 0, 1, n) - (np.e - 1)) for n in (10, 20)]
    assert np.isclose(errors[0] / errors[1], 4, rtol=0.01)


def test_simpson_rejects_odd_intervals():
    with pytest.raises(ValueError):
        quadrature.simpson(np.sin, 0, 1, 3)


@pytest.mark.parametrize("confidence", [0.95, 0.975, 0.99])
def test_es_integral_matches_closed_forms(confidence):
    normal = quadrature.expected_shortfall_from_quantile(stats.norm.ppf, confidence, n=256)
    assert np.isclose(normal, normal_es_from_moments(0, 1, confidence), rtol=1e-5)
    t_quantile = lambda u: stats.t.ppf(u, 5)
    student = quadrature.expected_shortfall_from_quantile(t_quantile, confidence, n=256)
    assert np.isclose(student, student_t_es_from_params(5, 0, 1, confidence), rtol=1e-3)


def test_gauss_legendre_beats_closed_rules():
    exact = normal_es_from_moments(0, 1, 0.99)
    error = {
        rule: abs(quadrature.expected_shortfall_from_quantile(stats.norm.ppf, 0.99, rule, 64) - exact)
        for rule in quadrature.RULES
    }
    assert error["gauss_legendre"] < error["simpson"] < error["trapezoid"]


def test_cornish_fisher_es_reduces_to_normal():
    assert np.isclose(cornish_fisher_es_from_moments(0, 1, 0, 0, 0.99), normal_es_from_moments(0, 1, 0.99), rtol=1e-4)
