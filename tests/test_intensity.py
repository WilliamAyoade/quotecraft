import numpy as np

from quotecraft.models.intensity import profile_fit


def test_recovers_intensity():
    rng = np.random.default_rng(3)
    A, k = 5.0, 40.0
    distances = np.array([0.01, 0.03])
    exposure_t = np.array([80_000.0, 80_000.0])
    lam = A * np.exp(-k * distances)
    counts = rng.poisson(lam * exposure_t)
    # represent exposure as one segment per distance, events at that distance
    event_delta = np.concatenate([np.full(int(c), d) for c, d in zip(counts, distances)])
    fit = profile_fit(distances, exposure_t, event_delta)
    print("intensity", fit, "counts", counts)
    assert abs(fit["A"] - A) / A < 0.10
    assert abs(fit["k"] - k) / k < 0.10
    assert fit["k_lo"] < fit["k"] < fit["k_hi"]
