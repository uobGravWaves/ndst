"""Known-answer and N-D tests for ndst. Needs no data files.

1. Hilbert mask (A1): each (k, -k) pair gets one 2 and one 0, self-paired coefficients
   1; the 1-D mask equals scipy.signal.hilbert's; Re(analytic signal) returns the
   input, in 1-D to 6-D.
2. 1-D: a cosine gives HA = amplitude and an ST phase that increases like +freqs (C1);
   two sines whose FFT coefficients tie exactly give HA = the true Hilbert envelope
   (the original sort-based mask got this 100% wrong); boosting is on by default (D1).
3. 2-D: a symmetric (real-spectrum) plane wave gives HA = amplitude; guided mode with
   two components of exactly equal |F| picks both.
4. Optional arguments and option-string positions (E1) give the same results as full
   calls.
5. N-D (G): an independent brute-force implementation (explicit -k search for the
   mask, one Gaussian over all dimensions, numpy.fft) agrees with ndst in 2-D to
   6-D for N x M, guided and cell scales, boosting, 'full', wavelength limits and
   float32 input. In 2-4-D, ndst also agrees with MATLAB (validation of
   2026-11-24, see docs/validation.md), which checks the brute-force reference itself.
6. 5-D known answers: a periodic plane wave gives HA = A = amplitude, HR = input and
   the true frequencies; two separated wave packets are each recovered at their centre.

Tolerances: 1e-12 for double-precision identities (mask, analytic signal). 1e-5
relative to the field maximum otherwise, because the spectrum and voices are single
precision (round-off ~1e-7). C and F1..FN take the value of the strongest voice, so
they may differ at near-tie points; those are allowed only where A agrees to 1e-5.

Run (about 1 minute), from the repository folder:
    pytest tests/test_ndst_known.py

Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/11/24

change log:
  2026/11/24 [Claude] created, from the v2 validation scripts
  2026/11/28 [Claude] nph_ndst_v2 renamed ndst
  2026/11/28 [Claude] PEP 8 names; imports the installed or src package
"""

import itertools
import warnings

import numpy as np
import pytest
import scipy.signal

from ndst import guided_fourier_scales, ndst, nph_hilbertmask

pytestmark = pytest.mark.filterwarnings("ignore")
MASK_SHAPES = [
    (1, 17),
    (1, 16),
    (9, 12),
    (8, 8),
    (5, 6, 7),
    (4, 6, 8),
    (3, 4, 5, 6),
    (4, 5, 6, 3, 4),
    (5, 5, 5, 5, 5),
    (6, 4, 6, 4, 6),
    (3, 4, 3, 4, 3, 4),
]


# ---------------------------------------------------------------------------------
# 1. mask
# ---------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", MASK_SHAPES, ids=str)
def test_mask_geometry(shape):
    m = nph_hilbertmask(shape)
    neg = np.roll(np.flip(m), 1, axis=tuple(range(len(shape))))  # m at -k (mod n)
    assert np.all((m + neg)[m != 1] == 2), "a pair does not have one 2 and one 0"
    assert np.all(neg[m == 1] == 1)
    # 0 and n/2 in each even dimension
    assert np.sum(m == 1) == 2 ** sum(n % 2 == 0 for n in shape if n > 1)
    if np.prod(shape) <= 5000:
        assert np.array_equal(m, brute_mask(shape))


@pytest.mark.parametrize("shape", MASK_SHAPES, ids=str)
def test_analytic_signal_real_part_is_input(shape):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(shape)
    x -= x.mean()
    rec = np.real(np.fft.ifftn(np.fft.fftn(x) * nph_hilbertmask(shape)))
    assert np.max(np.abs(rec - x)) < 1e-12


@pytest.mark.parametrize("n", [16, 17])
def test_mask_1d_equals_scipy_hilbert(n):
    x = np.random.default_rng(1).standard_normal(n)
    mine = np.fft.ifft(np.fft.fft(x) * nph_hilbertmask((1, n))[0])
    assert np.max(np.abs(mine - scipy.signal.hilbert(x))) < 1e-12


# ---------------------------------------------------------------------------------
# 2. 1-D
# ---------------------------------------------------------------------------------
def test_1d_cosine_amplitude_and_phase_sign():
    n, k0, amp = 256, 16, 2.0
    data = amp * np.cos(2 * np.pi * k0 * np.arange(n) / n + 0.3)
    st = ndst(data, np.arange(1, 40), 1.0, 1.0)
    i_s = int(np.argmax(np.abs(st["ST"][:, n // 2])))
    assert st["freqs"][0, i_s] == pytest.approx(k0 / n)
    phase = np.unwrap(np.angle(st["ST"][i_s, 64:192]))
    slope = np.median(np.diff(phase)) / (2 * np.pi)
    assert abs(slope - k0 / n) < 1e-6, "ST phase should increase like +freqs (C1)"
    assert np.max(np.abs(st["HA"][0] - amp)) < 1e-5


def test_1d_tied_coefficients_give_true_envelope():
    # sin + sin, periodic: the two pairs have exactly equal |imag(F)|, which the
    # sort-based mask interleaved
    n = 256
    x = np.arange(n)
    data = np.sin(2 * np.pi * 10 * x / n) + np.sin(2 * np.pi * 13 * x / n)
    true_env = np.abs(scipy.signal.hilbert(data))
    st = ndst(data, np.arange(1, 40), 1.0, 1.0, "noboost")
    assert np.max(np.abs(st["HA"][0] - true_env)) / np.max(true_env) < 1e-5


def test_1d_boost_on_by_default():
    data = np.random.default_rng(2).standard_normal(100)
    assert ndst(data, np.arange(1, 20), 1, 1)["AmplitudeBoosting"] == 1


# ---------------------------------------------------------------------------------
# 3. 2-D
# ---------------------------------------------------------------------------------
def grid2(n1=64, n2=48):
    return np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")


def test_2d_symmetric_plane_wave():
    x1, x2 = grid2()
    data = 3.0 * np.cos(2 * np.pi * (5 * x1 / 64 + 4 * x2 / 48))  # real, even spectrum
    st = ndst(data, [np.arange(-10, 11), np.arange(1, 11)], [1, 1], [0.25, 0.25])
    assert np.max(np.abs(st["HA"] - 3)) < 1e-4


def test_2d_guided_equal_amplitude_pairs():
    x1, x2 = grid2()
    data = np.cos(2 * np.pi * (5 * x1 / 64 + 4 * x2 / 48)) + np.cos(
        2 * np.pi * (-7 * x1 / 64 + 9 * x2 / 48)
    )
    st = ndst(data, 2, [1, 1], [0.25, 0.25])
    picked = {tuple(abs(int(v)) for v in col) for col in st["scales"].T}
    assert picked == {(5, 4), (7, 9)}


# ---------------------------------------------------------------------------------
# 4. optional arguments (E1)
# ---------------------------------------------------------------------------------
def same(a, b):
    keys = ("C", "A", "HA", "F1")
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in keys)


@pytest.fixture(scope="module")
def ins():
    rng = np.random.default_rng(3)
    return (
        rng.standard_normal(100),
        rng.standard_normal((40, 30)),
        rng.standard_normal((12, 10, 8)),
    )


def test_e1_defaults(ins):
    in1, in2, in3 = ins
    full_2d = ndst(
        in2, [np.arange(-15, 16), np.arange(1, 16)], [1, 1], [0.25, 0.25]
    )
    assert same(ndst(in2), full_2d)
    assert same(ndst(in1), ndst(in1, [np.arange(1, 16)], [1], [0.25]))
    assert ndst(in3, 20)["C"].shape == in3.shape


def test_e1_partial_arguments(ins):
    in2 = ins[1]
    assert same(ndst(in2, 50), ndst(in2, 50, [1, 1], [0.25, 0.25]))
    assert same(
        ndst(in2, 50, [2, 3]), ndst(in2, 50, [2, 3], [0.25, 0.25])
    )


def test_e1_option_positions(ins):
    in2 = ins[1]
    assert same(
        ndst(in2, 50, "maxwavelengths", [20, 20]),
        ndst(in2, 50, [1, 1], [0.25, 0.25], "maxwavelengths", [20, 20]),
    )
    assert same(ndst(in2, "noboost", 50), ndst(in2, 50, "noboost"))


# ---------------------------------------------------------------------------------
# 5. N-D against a brute-force reference
# ---------------------------------------------------------------------------------
def coord(n):
    """Integer FFT coordinate of each index; Nyquist (even n) is 0, as in nph_ndst."""
    x = np.array([i if i <= (n - 1) // 2 else i - n for i in range(n)], float)
    if n % 2 == 0:
        x[n // 2] = 0
    return x


def brute_mask(shape):
    m = np.zeros(shape)
    for k in itertools.product(*[range(n) for n in shape]):
        mk = tuple((-ki) % n for ki, n in zip(k, shape))
        a = np.ravel_multi_index(k, shape, order="F")
        b = np.ravel_multi_index(mk, shape, order="F")
        m[k] = 1 if a == b else (2 if a < b else 0)
    return m


def brute_st(data, scales, ps, c, boost=True, min_wl=None, max_wl=None):
    """scales: N x M array of scale combinations, or int (guided). Returns a dict like
    ndst."""
    data = np.asarray(data, float if data.dtype != np.float32 else np.float32)
    shape = data.shape
    n_dims = len(shape)
    ps = np.asarray(ps, float)
    c = np.asarray(c, float)
    xs = np.meshgrid(*[coord(n) for n in shape], indexing="ij")
    m = brute_mask(shape)
    if np.isscalar(scales):  # guided: strongest pairs
        fd = np.fft.fftn(data - data.mean())
        cand = [k for k in itertools.product(*[range(n) for n in shape]) if m[k] == 2]
        lin = [np.ravel_multi_index(k, shape, order="F") for k in cand]
        order = sorted(range(len(cand)), key=lambda i: (-abs(fd[cand[i]]), lin[i]))
        sel = []
        for i in order:
            s = np.array([xs[d][cand[i]] for d in range(n_dims)])
            if np.any(s == 0):
                continue
            lengths = np.array(shape) * ps / s
            if min_wl is not None and np.any(np.abs(lengths) < min_wl):
                continue
            if max_wl is not None and np.any(np.abs(lengths) > max_wl):
                continue
            sel.append(s)
        sc = np.array(sel[:scales]).T if sel else np.zeros((n_dims, 0))
    else:
        sc = np.asarray(scales, float)
    data0 = data - data.mean()
    # single spectrum, then double maths
    spec_masked = np.fft.fftn(data0).astype(np.complex64).astype(complex) * m
    best = np.zeros(shape, complex)
    fr = [np.zeros(shape) for _ in range(n_dims)]
    gmax = np.zeros(shape)
    voices = []
    for j in range(sc.shape[1]):
        s = sc[:, j]
        ea = sum((c[d] / s[d]) ** 2 * (xs[d] - s[d]) ** 2 for d in range(n_dims))
        eb = sum((c[d] / s[d]) ** 2 * (xs[d] + s[d]) ** 2 for d in range(n_dims))
        g = np.exp(-2 * np.pi**2 * ea) + np.exp(-2 * np.pi**2 * eb)
        gmax = np.maximum(gmax, g)
        v = np.fft.ifftn(spec_masked * g)
        voices.append(v)
        loc = np.abs(v) > np.abs(best)
        best[loc] = v[loc]
        for d in range(n_dims):
            fr[d][loc] = s[d] / (shape[d] * ps[d])
    gmax = gmax / gmax.max()
    gmax[m == 1] = 1
    hilb = np.fft.ifftn(spec_masked * gmax)
    out = {
        "C": best,
        "A": np.abs(best),
        "HA": np.abs(hilb),
        "HR": np.real(hilb),
        "allgws": gmax,
        "scales": sc,
        "ST": np.stack(voices, axis=-1) if voices else np.zeros(shape + (0,)),
    }
    for d in range(n_dims):
        out["F%d" % (d + 1)] = fr[d]
    if boost:
        h_in = np.fft.ifftn(np.fft.fftn(data0) * m)
        cb = best * (np.mean(np.abs(h_in)) / np.mean(np.abs(best)))
        cb = cb * np.abs(np.sqrt(cb * np.conj(h_in))) / np.abs(cb)
        out["C"] = cb
        out["A"] = np.abs(cb)
        out["BoostFactor"] = np.abs(cb) / np.abs(best)
    return out


def assert_close(got, ref, field_names):
    """Continuous fields to 1e-5 of the field maximum; C and F* may differ only where
    A agrees (near-ties)."""
    sel = np.zeros(got["A"].shape, bool)
    for k in field_names:
        a, b = np.asarray(got[k]), np.asarray(ref[k])
        assert a.shape == b.shape, "%s shape %s vs %s" % (k, a.shape, b.shape)
        if k.startswith("F") or k == "C":
            sel |= np.abs(a - b) > 1e-4 * np.max(np.abs(b))
        else:
            rel = np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)
            assert rel < 1e-5, "%s differs by %.1e of its maximum" % (k, rel)
    a_diff = np.abs(got["A"] - ref["A"])[sel]
    assert np.all(a_diff <= 1e-5 * np.max(ref["A"])), "C or F differs where A does too"


def packets(rng, shape, n_waves=2):
    xs = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    out = np.zeros(shape)
    for _ in range(n_waves):
        ph = 2 * np.pi * rng.random()
        env = 1.0
        for d, n in enumerate(shape):
            k = rng.integers(1, max(2, n // 2)) * rng.choice([-1, 1])
            ph = ph + 2 * np.pi * xs[d] * k / n
            # (random draws in the original order: centre, then width)
            centre = rng.random() * n
            width = n * (0.3 + 0.5 * rng.random())
            env = env * np.exp(-(((xs[d] - centre) / width) ** 2))
        out += (1 + 2 * rng.random()) * env * np.cos(ph)
    return out + 0.2 * rng.standard_normal(shape) + 3


def rand_scales(rng, shape, m):
    sc = np.vstack([rng.integers(-(n // 2 - 1), n // 2, m) for n in shape])
    sc = sc.astype(float)
    sc[-1] = np.abs(sc[-1])
    sc[sc == 0] = 1
    return sc


ND_SHAPES = [
    (24, 20),
    (10, 9, 8),
    (7, 6, 8, 5),
    (6, 5, 4, 5, 6),
    (5, 6, 5, 6, 5),
    (8, 7, 6, 5, 4),
    (4, 5, 4, 3, 4, 5),
]


@pytest.fixture(params=ND_SHAPES, ids=str)
def nd_case(request):
    shape = request.param
    n_dims = len(shape)
    rng = np.random.default_rng(sum(shape) * 7 + n_dims)
    return (
        shape,
        packets(rng, shape),
        0.5 + 3 * rng.random(n_dims),
        0.2 + 0.6 * rng.random(n_dims),
        rand_scales(rng, shape, 25),
    )


def fields(n_dims, *extra):
    base = ["C", "A", "HA", "HR", "allgws"] + list(extra)
    return base + ["F%d" % (d + 1) for d in range(n_dims)]


def test_nd_vector_scales_noboost_full(nd_case):
    shape, data, ps, c, sc = nd_case
    assert_close(
        ndst(data, sc, ps, c, "noboost", "full"),
        brute_st(data, sc, ps, c, boost=False),
        fields(len(shape), "ST"),
    )


def test_nd_vector_scales_boost(nd_case):
    shape, data, ps, c, sc = nd_case
    assert_close(
        ndst(data, sc, ps, c),
        brute_st(data, sc, ps, c),
        fields(len(shape), "BoostFactor"),
    )


def test_nd_guided(nd_case):
    shape, data, ps, c, _ = nd_case
    p = ndst(data, 30, ps, c)
    b = brute_st(data, 30, ps, c)
    assert np.array_equal(p["scales"], b["scales"])
    assert_close(p, b, fields(len(shape), "BoostFactor"))


def test_nd_guided_wavelength_limits(nd_case):
    shape, data, ps, c, _ = nd_case
    lengths = np.array(shape) * ps
    min_wl = 0.2 * lengths  # keeps |s| in [2, 5]; may leave none
    max_wl = 0.7 * lengths
    p = ndst(
        data, 30, ps, c, "noboost", "minwavelengths", min_wl, "maxwavelengths", max_wl
    )
    b = brute_st(data, 30, ps, c, boost=False, min_wl=min_wl, max_wl=max_wl)
    assert np.array_equal(p["scales"], b["scales"])


def test_guided_fourier_scales(nd_case):
    """The selection step on its own gives the scales guided mode uses (exactly), and
    passing them back as explicit scales gives the same transform."""
    shape, data, ps, c, _ = nd_case
    lengths = np.array(shape) * ps
    p = ndst(data, 30, ps, c, "noboost", "full")
    sc, wl = guided_fourier_scales(data, 30, ps)
    assert np.array_equal(sc, p["scales"])
    assert np.array_equal(wl, lengths[:, None] / sc)
    # the same voices given explicitly: to round-off (guided mode removes the mean
    # twice), tolerance as assert_close
    q = ndst(data, sc, ps, c, "noboost", "full")
    assert_close(q, p, fields(len(shape), "ST"))
    # in two batches of voices: each voice is computed on its own, so bit-identical
    q1 = ndst(data, sc[:, :12], ps, c, "noboost", "full")
    q2 = ndst(data, sc[:, 12:], ps, c, "noboost", "full")
    assert np.array_equal(np.concatenate([q1["ST"], q2["ST"]], axis=-1), q["ST"])
    # None: every candidate, in the same order, without a warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        every, _ = guided_fourier_scales(data, None, ps)
    assert every.shape[1] >= 30 and np.array_equal(every[:, :30], sc)
    assert not np.any(every == 0)
    # wavelength limits and 'nozeromean', against ndst
    min_wl = 0.2 * lengths
    max_wl = 0.7 * lengths
    p = ndst(
        data, 30, ps, c, "noboost", "minwavelengths", min_wl, "maxwavelengths", max_wl
    )
    sc, _ = guided_fourier_scales(data, 30, ps, min_wl, max_wl)
    assert np.array_equal(sc, p["scales"])
    p = ndst(data, 30, ps, c, "noboost", "nozeromean")
    sc, _ = guided_fourier_scales(data, 30, ps, zero_mean=False)
    assert np.array_equal(sc, p["scales"])


def test_guided_fourier_scales_errors():
    with pytest.raises(ValueError):
        guided_fourier_scales(np.arange(16.0), 3)  # 1-D
    with pytest.raises(ValueError):
        guided_fourier_scales(np.zeros((8, 6)), 3, [1.0, 2.0, 3.0])
    with pytest.warns(UserWarning, match="Too many"):
        sc, _ = guided_fourier_scales(np.random.default_rng(0).random((8, 6)), 1000)
    assert sc.shape[0] == 2 and 0 < sc.shape[1] < 1000


def test_5d_cell_scales():
    rng = np.random.default_rng(50)
    shape = (6, 5, 6, 5, 6)
    data = packets(rng, shape)
    ps = np.ones(5)
    c = 0.25 * np.ones(5)
    cell = [
        np.array([-2, 1, 2]),
        np.array([-1, 2]),
        np.array([1, -2]),
        np.array([1, 2]),
        np.array([1, 2]),
    ]
    p = ndst(data, cell, ps, c, "full")
    assert p["ST"].shape == shape + (3, 2, 2, 2, 2)
    p["ST"] = p["ST"].reshape(shape + (-1,), order="F")
    grids = np.meshgrid(*[np.sort(v) for v in cell], indexing="ij")
    sc = np.vstack([g.ravel(order="F") for g in grids]).astype(float)
    assert_close(p, brute_st(data, sc, ps, c), fields(5, "BoostFactor", "ST"))


def test_5d_float32_input():
    rng = np.random.default_rng(51)
    shape = (6, 5, 6, 5, 6)
    data = packets(rng, shape).astype(np.float32)
    sc = rand_scales(rng, shape, 20)
    ps = np.ones(5)
    c = 0.25 * np.ones(5)
    assert_close(
        ndst(data, sc, ps, c),
        brute_st(data, sc, ps, c),
        fields(5, "BoostFactor"),
    )


# ---------------------------------------------------------------------------------
# 6. 5-D known answers
# ---------------------------------------------------------------------------------
def test_5d_plane_wave():
    shape = (12, 10, 8, 10, 12)
    ps = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
    k_vec = np.array([2, -3, 1, 2, 3])
    xs = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    data = 2.5 * np.cos(
        2 * np.pi * sum(k_vec[d] * xs[d] / shape[d] for d in range(5)) + 0.7
    )
    k_col = k_vec.reshape(5, 1).astype(float)
    p = ndst(data, k_col, ps, 0.25 * np.ones(5), "noboost")
    assert np.max(np.abs(p["HA"] - 2.5)) < 1e-5
    assert np.max(np.abs(p["A"] - 2.5)) < 1e-5
    assert np.max(np.abs(p["HR"] - data)) < 1e-5
    pg = ndst(data, 5, ps, 0.25 * np.ones(5), "noboost")
    assert np.array_equal(pg["scales"][:, 0], k_vec), "guided mode should pick the wave"
    true_f = k_vec / (np.array(shape) * ps)
    assert all(
        np.allclose(pg["F%d" % (d + 1)], true_f[d], rtol=1e-6) for d in range(5)
    )


def test_5d_two_packets():
    # 2.8 million points, 60 guided scales: about 20 s
    shape = (24, 20, 16, 20, 24)
    xs = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    k_a, k_b = np.array([3, -2, 2, 3, 4]), np.array([-5, 4, 3, -2, 6])
    cen_a, cen_b = (6, 5, 4, 5, 6), (18, 15, 12, 15, 18)

    def env(cen):
        r2 = sum(((xs[d] - cen[d]) / (0.3 * shape[d])) ** 2 for d in range(5))
        return np.exp(-r2)

    def wave(k_vec):
        return np.cos(2 * np.pi * sum(k_vec[d] * xs[d] / shape[d] for d in range(5)))

    data = 2.0 * env(cen_a) * wave(k_a) + 1.0 * env(cen_b) * wave(k_b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = ndst(data, 60, np.ones(5), 0.25 * np.ones(5))
    for cen, k_vec in ((cen_a, k_a), (cen_b, k_b)):
        got = np.array([p["F%d" % (d + 1)][cen] * shape[d] for d in range(5)])
        assert np.allclose(got, k_vec) or np.allclose(got, -k_vec), (
            "wavevector at centre %s: got %s, true %s" % (cen, got, k_vec)
        )
