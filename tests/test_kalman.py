import numpy as np

from quotecraft.models.kalman import fit_variances, simulate


def test_mle_recovers_variances():
    q = 1e-6
    r = np.array([1e-5, 4e-5, 2e-4])
    t, z, obs = simulate(q, r, n=4000, dt=1.0, seed=7)
    got = fit_variances(t, z, obs)
    true = np.array([q, *r])
    rel = np.abs(got - true) / true
    print("recovered", got, "rel", rel)
    assert np.all(rel < 0.10)
