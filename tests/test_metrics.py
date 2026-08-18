import numpy as np

from metrics import trapezoid_integral


def test_trapezoid_integral_matches_piecewise_linear_area():
    coordinates = np.asarray([0.0, 0.25, 1.0], dtype=np.float64)
    values = np.asarray([1.0, 0.5, 0.0], dtype=np.float64)

    assert np.isclose(trapezoid_integral(values, coordinates), 0.375)
