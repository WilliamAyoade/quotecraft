import numpy as np

from quotecraft.models.smile import fit_smile


def test_recovers_quadratic_and_keeps_c_nonnegative():
    k = np.linspace(-0.25, 0.25, 25)
    w = 0.04 + 0.01 * k + 0.3 * k ** 2
    fit = fit_smile(k, w, np.ones_like(k))
    assert abs(fit["a"] - 0.04) < 1e-6
    assert abs(fit["b"] - 0.01) < 1e-6
    assert abs(fit["c"] - 0.3) < 1e-6
    # noise that would push an unconstrained c below zero
    rng = np.random.default_rng(1)
    w2 = 0.05 + 0.0 * k + rng.normal(0, 0.0005, k.size)
    w2 = np.maximum(w2, 1e-4)
    fit2 = fit_smile(k, w2, np.ones_like(k))
    assert fit2["c"] >= 0
