"""'zeroscales' option: zero scales kept in chosen dimensions (axis-aligned waves).

Tolerances: amplitudes 5 % (window leakage of a periodic plane wave is below 1 %);
wavenumbers exact (on-bin waves).

Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/12/10
"""

# ruff: noqa: E741  (l is the standard y-wavenumber symbol)

import numpy as np
import pytest

from ndst import guided_fourier_scales, ndst

pytestmark = pytest.mark.filterwarnings("ignore")
NX, NY, NZ = 40, 32, 24


def wave(k, l, m):
    """Cosine with k, l, m cycles across the box, amplitude 2."""
    x, y, z = np.meshgrid(np.arange(NX) / NX, np.arange(NY) / NY,
                          np.arange(NZ) / NZ, indexing="ij")
    return 2.0 * np.cos(2 * np.pi * (k * x + l * y + m * z))


def centre(a):
    return a[NX // 4:-NX // 4, NY // 4:-NY // 4, NZ // 4:-NZ // 4]


@pytest.mark.parametrize("k, l", [(5, 0), (0, 4)])
def test_axis_aligned_wave_found_only_with_zeroscales(k, l):
    data = wave(k, l, 3) + 0.01 * np.random.default_rng(1).standard_normal(
        (NX, NY, NZ))
    plain = ndst(data, 200, [1, 1, 1], [0.25] * 3, "noboost")
    st = ndst(data, 200, [1, 1, 1], [0.25] * 3, "noboost",
              "zeroscales", [True, True, False])
    np.testing.assert_allclose(np.median(centre(st["A"])), 2.0, rtol=0.05)
    sign = np.sign(np.median(centre(st["F3"])))
    for f, true, n in ((st["F1"], k, NX), (st["F2"], l, NY), (st["F3"], 3, NZ)):
        assert np.all(np.isclose(centre(f) * sign, true / n))
    assert np.median(centre(plain["A"])) < 0.5 * 2.0


def test_default_unchanged_by_false_mask():
    data = wave(5, 2, 3)
    a = ndst(data, 50, [1, 1, 1], [0.25] * 3)
    b = ndst(data, 50, [1, 1, 1], [0.25] * 3, "zeroscales", [False] * 3)
    for key in ("C", "A", "F1", "F2", "F3"):
        np.testing.assert_array_equal(a[key], b[key])


def test_guided_scales_rules():
    data = np.random.default_rng(2).standard_normal((NX, NY, NZ))
    scales, _ = guided_fourier_scales(data, None, zero_scales=[True, True, False])
    assert np.all(scales[2] != 0)                         # not allowed there
    assert np.all(np.any(scales[:2] != 0, axis=0))        # not zero in the whole group
    assert np.any(scales[0] == 0) and np.any(scales[1] == 0)
    # Nyquist elements (index n/2, scale 0 in the numbering) are not zero scales
    n_zero_x = np.count_nonzero((scales[0] == 0))
    plain, _ = guided_fourier_scales(data, None)
    assert scales.shape[1] - plain.shape[1] == n_zero_x + np.count_nonzero(
        (scales[1] == 0) & (scales[0] != 0))
    # explicit scales: the all-zero-group column is dropped
    st = ndst(data, np.array([[0, 0, 2], [0, 3, 0], [4, 4, 4]]), [1, 1, 1],
              [0.25] * 3, "zeroscales", [True, True, False])
    np.testing.assert_array_equal(st["scales"], [[0, 2], [3, 0], [4, 4]])


def test_cell_scales_refused():
    with pytest.raises(ValueError, match="zeroscales"):
        ndst(wave(1, 1, 1), [np.arange(-3, 4)] * 3, [1, 1, 1], [0.25] * 3,
             "zeroscales", [True, True, False])


def test_zero_scales_not_favoured_on_noise():
    # a wider zero-scale window (sized from the other dimensions' wavenumber) won
    # at 61 % of points of white noise with 2 % of the candidates (2026-12-11)
    rng = np.random.default_rng(0)
    share = []
    for _ in range(3):
        st = ndst(rng.standard_normal((90, 135)), 1000, [13.5, 18.0], [0.25] * 2,
                  "noboost", "zeroscales", [True, True])
        share.append(np.mean((st["F1"] == 0) | (st["F2"] == 0)))
    candidates = np.mean(np.any(st["scales"] == 0, axis=0))
    assert np.mean(share) <= 2 * candidates
