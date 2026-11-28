"""Known-answer and N-D tests for ndstockwell. Needs no data files.

1. Hilbert mask (A1): each (k, -k) pair gets one 2 and one 0, self-paired coefficients 1; the
   1-D mask equals scipy.signal.hilbert's; Re(analytic signal) returns the input, in 1-D to 6-D.
2. 1-D: a cosine gives HA = amplitude and an ST phase that increases like +freqs (C1); two sines
   whose FFT coefficients tie exactly give HA = the true Hilbert envelope (the original
   sort-based mask got this 100% wrong); boosting is on by default (D1).
3. 2-D: a symmetric (real-spectrum) plane wave gives HA = amplitude; guided mode with two
   components of exactly equal |F| picks both.
4. Optional arguments and option-string positions (E1) give the same results as full calls.
5. N-D (G): an independent brute-force implementation (explicit -k search for the mask, one
   Gaussian over all dimensions, numpy.fft) agrees with ndstockwell in 2-D to 6-D for N x M,
   guided and cell scales, boosting, 'full', wavelength limits and float32 input. In 2-4-D,
   ndstockwell also agrees with MATLAB (validation of 2026-11-24, see ndstockwell.md), which
   checks the brute-force reference itself.
6. 5-D known answers: a periodic plane wave gives HA = A = amplitude, HR = input and the true
   frequencies; two separated wave packets are each recovered at their centre.

Tolerances: 1e-12 for double-precision identities (mask, analytic signal). 1e-5 relative to the
field maximum otherwise, because the spectrum and voices are single precision (round-off ~1e-7).
C and F1..FN take the value of the strongest voice, so they may differ at near-tie points; those
are allowed only where A agrees to 1e-5.

Run (about 1 minute):
    ~/.venvs/gw-analysis/bin/python -m pytest <this folder>/test_ndstockwell_known.py

Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/11/24

change log:
  2026/11/24 [Claude] created, from the v2 validation scripts
  2026/11/28 [Claude] nph_ndst_v2 renamed ndstockwell
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pytest
import scipy.signal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the folder holding ndstockwell.py
from ndstockwell import ndstockwell, nph_hilbertmask   # noqa: E402

pytestmark = pytest.mark.filterwarnings('ignore')
MaskShapes = [(1, 17), (1, 16), (9, 12), (8, 8), (5, 6, 7), (4, 6, 8), (3, 4, 5, 6),
              (4, 5, 6, 3, 4), (5, 5, 5, 5, 5), (6, 4, 6, 4, 6), (3, 4, 3, 4, 3, 4)]


# ---------------------------------------------------------------------------------------------
# 1. mask
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize('Shape', MaskShapes, ids=str)
def test_mask_geometry(Shape):
    m = nph_hilbertmask(Shape)
    Neg = np.roll(np.flip(m), 1, axis=tuple(range(len(Shape))))     # m at -k (mod n)
    assert np.all((m + Neg)[m != 1] == 2), 'a pair does not have one 2 and one 0'
    assert np.all(Neg[m == 1] == 1)
    assert np.sum(m == 1) == 2 ** sum(n % 2 == 0 for n in Shape if n > 1)   # 0 and n/2 in each even dim
    if np.prod(Shape) <= 5000:
        assert np.array_equal(m, brute_mask(Shape))


@pytest.mark.parametrize('Shape', MaskShapes, ids=str)
def test_analytic_signal_real_part_is_input(Shape):
    rng = np.random.default_rng(0)
    x = rng.standard_normal(Shape); x -= x.mean()
    Rec = np.real(np.fft.ifftn(np.fft.fftn(x) * nph_hilbertmask(Shape)))
    assert np.max(np.abs(Rec - x)) < 1e-12


@pytest.mark.parametrize('n', [16, 17])
def test_mask_1d_equals_scipy_hilbert(n):
    x = np.random.default_rng(1).standard_normal(n)
    Mine = np.fft.ifft(np.fft.fft(x) * nph_hilbertmask((1, n))[0])
    assert np.max(np.abs(Mine - scipy.signal.hilbert(x))) < 1e-12


# ---------------------------------------------------------------------------------------------
# 2. 1-D
# ---------------------------------------------------------------------------------------------
def test_1d_cosine_amplitude_and_phase_sign():
    n, k0, Amp = 256, 16, 2.0
    IN = Amp * np.cos(2 * np.pi * k0 * np.arange(n) / n + 0.3)
    S = ndstockwell(IN, np.arange(1, 40), 1.0, 1.0)
    iS = int(np.argmax(np.abs(S['ST'][:, n // 2])))
    assert S['freqs'][0, iS] == pytest.approx(k0 / n)
    Slope = np.median(np.diff(np.unwrap(np.angle(S['ST'][iS, 64:192])))) / (2 * np.pi)
    assert abs(Slope - k0 / n) < 1e-6, 'ST phase should increase like +freqs (C1)'
    assert np.max(np.abs(S['HA'][0] - Amp)) < 1e-5


def test_1d_tied_coefficients_give_true_envelope():
    # sin + sin, periodic: the two pairs have exactly equal |imag(F)|, which the sort-based mask interleaved
    n = 256; x = np.arange(n)
    IN = np.sin(2 * np.pi * 10 * x / n) + np.sin(2 * np.pi * 13 * x / n)
    TrueEnv = np.abs(scipy.signal.hilbert(IN))
    S = ndstockwell(IN, np.arange(1, 40), 1.0, 1.0, 'noboost')
    assert np.max(np.abs(S['HA'][0] - TrueEnv)) / np.max(TrueEnv) < 1e-5


def test_1d_boost_on_by_default():
    IN = np.random.default_rng(2).standard_normal(100)
    assert ndstockwell(IN, np.arange(1, 20), 1, 1)['AmplitudeBoosting'] == 1


# ---------------------------------------------------------------------------------------------
# 3. 2-D
# ---------------------------------------------------------------------------------------------
def grid2(n1=64, n2=48):
    return np.meshgrid(np.arange(n1), np.arange(n2), indexing='ij')


def test_2d_symmetric_plane_wave():
    X1, X2 = grid2()
    IN = 3.0 * np.cos(2 * np.pi * (5 * X1 / 64 + 4 * X2 / 48))     # real, even spectrum
    S = ndstockwell(IN, [np.arange(-10, 11), np.arange(1, 11)], [1, 1], [0.25, 0.25])
    assert np.max(np.abs(S['HA'] - 3)) < 1e-4


def test_2d_guided_equal_amplitude_pairs():
    X1, X2 = grid2()
    IN = np.cos(2 * np.pi * (5 * X1 / 64 + 4 * X2 / 48)) + np.cos(2 * np.pi * (-7 * X1 / 64 + 9 * X2 / 48))
    S = ndstockwell(IN, 2, [1, 1], [0.25, 0.25])
    assert {tuple(abs(int(v)) for v in c) for c in S['scales'].T} == {(5, 4), (7, 9)}


# ---------------------------------------------------------------------------------------------
# 4. optional arguments (E1)
# ---------------------------------------------------------------------------------------------
def same(A, B):
    return all(np.array_equal(np.asarray(A[k]), np.asarray(B[k])) for k in ('C', 'A', 'HA', 'F1'))


@pytest.fixture(scope='module')
def ins():
    rng = np.random.default_rng(3)
    return rng.standard_normal(100), rng.standard_normal((40, 30)), rng.standard_normal((12, 10, 8))


def test_e1_defaults(ins):
    IN1, IN2, IN3 = ins
    assert same(ndstockwell(IN2), ndstockwell(IN2, [np.arange(-15, 16), np.arange(1, 16)], [1, 1], [0.25, 0.25]))
    assert same(ndstockwell(IN1), ndstockwell(IN1, [np.arange(1, 16)], [1], [0.25]))
    assert ndstockwell(IN3, 20)['C'].shape == IN3.shape


def test_e1_partial_arguments(ins):
    IN2 = ins[1]
    assert same(ndstockwell(IN2, 50), ndstockwell(IN2, 50, [1, 1], [0.25, 0.25]))
    assert same(ndstockwell(IN2, 50, [2, 3]), ndstockwell(IN2, 50, [2, 3], [0.25, 0.25]))


def test_e1_option_positions(ins):
    IN2 = ins[1]
    assert same(ndstockwell(IN2, 50, 'maxwavelengths', [20, 20]),
                ndstockwell(IN2, 50, [1, 1], [0.25, 0.25], 'maxwavelengths', [20, 20]))
    assert same(ndstockwell(IN2, 'noboost', 50), ndstockwell(IN2, 50, 'noboost'))


# ---------------------------------------------------------------------------------------------
# 5. N-D against a brute-force reference
# ---------------------------------------------------------------------------------------------
def coord(n):
    """Integer FFT coordinate of each index; Nyquist (even n) is 0, as in nph_ndst."""
    x = np.array([i if i <= (n - 1) // 2 else i - n for i in range(n)], float)
    if n % 2 == 0:
        x[n // 2] = 0
    return x


def brute_mask(Shape):
    m = np.zeros(Shape)
    for k in itertools.product(*[range(n) for n in Shape]):
        mk = tuple((-ki) % n for ki, n in zip(k, Shape))
        a = np.ravel_multi_index(k, Shape, order='F'); b = np.ravel_multi_index(mk, Shape, order='F')
        m[k] = 1 if a == b else (2 if a < b else 0)
    return m


def brute_st(IN, Scales, PS, C, Boost=True, MinWL=None, MaxWL=None):
    """Scales: N x M array of scale combinations, or int (guided). Returns a dict like ndstockwell."""
    IN = np.asarray(IN, float if IN.dtype != np.float32 else np.float32)
    Shape = IN.shape; N = len(Shape); PS = np.asarray(PS, float); C = np.asarray(C, float)
    X = np.meshgrid(*[coord(n) for n in Shape], indexing='ij')
    m = brute_mask(Shape)
    if np.isscalar(Scales):                                   # guided: strongest pairs
        Fd = np.fft.fftn(IN - IN.mean())
        Cand = [k for k in itertools.product(*[range(n) for n in Shape]) if m[k] == 2]
        Lin = [np.ravel_multi_index(k, Shape, order='F') for k in Cand]
        Order = sorted(range(len(Cand)), key=lambda i: (-abs(Fd[Cand[i]]), Lin[i]))
        Sel = []
        for i in Order:
            s = np.array([X[d][Cand[i]] for d in range(N)])
            if np.any(s == 0):
                continue
            L = np.array(Shape) * PS / s
            if MinWL is not None and np.any(np.abs(L) < MinWL):
                continue
            if MaxWL is not None and np.any(np.abs(L) > MaxWL):
                continue
            Sel.append(s)
        S = np.array(Sel[:Scales]).T if Sel else np.zeros((N, 0))
    else:
        S = np.asarray(Scales, float)
    IN0 = IN - IN.mean()
    FM = np.fft.fftn(IN0).astype(np.complex64).astype(complex) * m   # single spectrum, then double maths
    Best = np.zeros(Shape, complex); Fr = [np.zeros(Shape) for _ in range(N)]; Gmax = np.zeros(Shape); Voices = []
    for j in range(S.shape[1]):
        s = S[:, j]
        EA = sum((C[d] / s[d]) ** 2 * (X[d] - s[d]) ** 2 for d in range(N))
        EB = sum((C[d] / s[d]) ** 2 * (X[d] + s[d]) ** 2 for d in range(N))
        g = np.exp(-2 * np.pi ** 2 * EA) + np.exp(-2 * np.pi ** 2 * EB)
        Gmax = np.maximum(Gmax, g)
        V = np.fft.ifftn(FM * g); Voices.append(V)
        Loc = np.abs(V) > np.abs(Best)
        Best[Loc] = V[Loc]
        for d in range(N):
            Fr[d][Loc] = s[d] / (Shape[d] * PS[d])
    Gmax = Gmax / Gmax.max(); Gmax[m == 1] = 1
    H = np.fft.ifftn(FM * Gmax)
    Out = {'C': Best, 'A': np.abs(Best), 'HA': np.abs(H), 'HR': np.real(H), 'allgws': Gmax, 'scales': S,
           'ST': np.stack(Voices, axis=-1) if Voices else np.zeros(Shape + (0,))}
    for d in range(N):
        Out['F%d' % (d + 1)] = Fr[d]
    if Boost:
        Hin = np.fft.ifftn(np.fft.fftn(IN0) * m)
        Cb = Best * (np.mean(np.abs(Hin)) / np.mean(np.abs(Best)))
        Cb = Cb * np.abs(np.sqrt(Cb * np.conj(Hin))) / np.abs(Cb)
        Out['C'] = Cb; Out['A'] = np.abs(Cb); Out['BoostFactor'] = np.abs(Cb) / np.abs(Best)
    return Out


def assert_close(P, B, Fields):
    """Continuous fields to 1e-5 of the field maximum; C and F* may differ only where A agrees (near-ties)."""
    Sel = np.zeros(P['A'].shape, bool)
    for k in Fields:
        a, b = np.asarray(P[k]), np.asarray(B[k])
        assert a.shape == b.shape, '%s shape %s vs %s' % (k, a.shape, b.shape)
        if k.startswith('F') or k == 'C':
            Sel |= np.abs(a - b) > 1e-4 * np.max(np.abs(b))
        else:
            Rel = np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)
            assert Rel < 1e-5, '%s differs by %.1e of its maximum' % (k, Rel)
    assert np.all(np.abs(P['A'] - B['A'])[Sel] <= 1e-5 * np.max(B['A'])), 'C or F differs where A differs too'


def packets(rng, Shape, NW=2):
    X = np.meshgrid(*[np.arange(n) for n in Shape], indexing='ij'); Out = np.zeros(Shape)
    for _ in range(NW):
        Ph = 2 * np.pi * rng.random(); Env = 1.0
        for d, n in enumerate(Shape):
            Ph = Ph + 2 * np.pi * X[d] * rng.integers(1, max(2, n // 2)) * rng.choice([-1, 1]) / n
            Env = Env * np.exp(-((X[d] - rng.random() * n) / (n * (0.3 + 0.5 * rng.random()))) ** 2)
        Out += (1 + 2 * rng.random()) * Env * np.cos(Ph)
    return Out + 0.2 * rng.standard_normal(Shape) + 3


def rand_scales(rng, Shape, M):
    S = np.vstack([rng.integers(-(n // 2 - 1), n // 2, M) for n in Shape]).astype(float)
    S[-1] = np.abs(S[-1]); S[S == 0] = 1
    return S


NDShapes = [(24, 20), (10, 9, 8), (7, 6, 8, 5), (6, 5, 4, 5, 6), (5, 6, 5, 6, 5), (8, 7, 6, 5, 4), (4, 5, 4, 3, 4, 5)]


@pytest.fixture(params=NDShapes, ids=str)
def nd_case(request):
    Shape = request.param; N = len(Shape)
    rng = np.random.default_rng(sum(Shape) * 7 + N)
    return Shape, packets(rng, Shape), 0.5 + 3 * rng.random(N), 0.2 + 0.6 * rng.random(N), rand_scales(rng, Shape, 25)


def fields(N, *Extra):
    return ['C', 'A', 'HA', 'HR', 'allgws'] + list(Extra) + ['F%d' % (d + 1) for d in range(N)]


def test_nd_vector_scales_noboost_full(nd_case):
    Shape, IN, PS, C, S = nd_case
    assert_close(ndstockwell(IN, S, PS, C, 'noboost', 'full'), brute_st(IN, S, PS, C, Boost=False), fields(len(Shape), 'ST'))


def test_nd_vector_scales_boost(nd_case):
    Shape, IN, PS, C, S = nd_case
    assert_close(ndstockwell(IN, S, PS, C), brute_st(IN, S, PS, C), fields(len(Shape), 'BoostFactor'))


def test_nd_guided(nd_case):
    Shape, IN, PS, C, _ = nd_case
    P = ndstockwell(IN, 30, PS, C); B = brute_st(IN, 30, PS, C)
    assert np.array_equal(P['scales'], B['scales'])
    assert_close(P, B, fields(len(Shape), 'BoostFactor'))


def test_nd_guided_wavelength_limits(nd_case):
    Shape, IN, PS, C, _ = nd_case
    L = np.array(Shape) * PS; MinWL = 0.2 * L; MaxWL = 0.7 * L     # keeps |s| in [2, 5]; may leave none
    P = ndstockwell(IN, 30, PS, C, 'noboost', 'minwavelengths', MinWL, 'maxwavelengths', MaxWL)
    B = brute_st(IN, 30, PS, C, Boost=False, MinWL=MinWL, MaxWL=MaxWL)
    assert np.array_equal(P['scales'], B['scales'])


def test_5d_cell_scales():
    rng = np.random.default_rng(50)
    Shape = (6, 5, 6, 5, 6); IN = packets(rng, Shape); PS = np.ones(5); C = 0.25 * np.ones(5)
    Cell = [np.array([-2, 1, 2]), np.array([-1, 2]), np.array([1, -2]), np.array([1, 2]), np.array([1, 2])]
    P = ndstockwell(IN, Cell, PS, C, 'full')
    assert P['ST'].shape == Shape + (3, 2, 2, 2, 2)
    P['ST'] = P['ST'].reshape(Shape + (-1,), order='F')
    S = np.vstack([g.ravel(order='F') for g in np.meshgrid(*[np.sort(c) for c in Cell], indexing='ij')]).astype(float)
    assert_close(P, brute_st(IN, S, PS, C), fields(5, 'BoostFactor', 'ST'))


def test_5d_float32_input():
    rng = np.random.default_rng(51)
    Shape = (6, 5, 6, 5, 6); IN = packets(rng, Shape).astype(np.float32); S = rand_scales(rng, Shape, 20)
    PS = np.ones(5); C = 0.25 * np.ones(5)
    assert_close(ndstockwell(IN, S, PS, C), brute_st(IN, S, PS, C), fields(5, 'BoostFactor'))


# ---------------------------------------------------------------------------------------------
# 6. 5-D known answers
# ---------------------------------------------------------------------------------------------
def test_5d_plane_wave():
    Shape = (12, 10, 8, 10, 12); PS = np.array([1.0, 2.0, 0.5, 3.0, 1.5]); K = np.array([2, -3, 1, 2, 3])
    X = np.meshgrid(*[np.arange(n) for n in Shape], indexing='ij')
    IN = 2.5 * np.cos(2 * np.pi * sum(K[d] * X[d] / Shape[d] for d in range(5)) + 0.7)
    P = ndstockwell(IN, K.reshape(5, 1).astype(float), PS, 0.25 * np.ones(5), 'noboost')
    assert np.max(np.abs(P['HA'] - 2.5)) < 1e-5
    assert np.max(np.abs(P['A'] - 2.5)) < 1e-5
    assert np.max(np.abs(P['HR'] - IN)) < 1e-5
    Pg = ndstockwell(IN, 5, PS, 0.25 * np.ones(5), 'noboost')
    assert np.array_equal(Pg['scales'][:, 0], K), 'guided mode should pick the wave first'
    TrueF = K / (np.array(Shape) * PS)
    assert all(np.allclose(Pg['F%d' % (d + 1)], TrueF[d], rtol=1e-6) for d in range(5))


def test_5d_two_packets():
    # 2.8 million points, 60 guided scales: about 20 s
    Shape = (24, 20, 16, 20, 24); X = np.meshgrid(*[np.arange(n) for n in Shape], indexing='ij')
    Ka, Kb = np.array([3, -2, 2, 3, 4]), np.array([-5, 4, 3, -2, 6])
    Ca, Cb = (6, 5, 4, 5, 6), (18, 15, 12, 15, 18)

    def env(Cen):
        return np.exp(-sum(((X[d] - Cen[d]) / (0.3 * Shape[d])) ** 2 for d in range(5)))

    def wave(K):
        return np.cos(2 * np.pi * sum(K[d] * X[d] / Shape[d] for d in range(5)))

    IN = 2.0 * env(Ca) * wave(Ka) + 1.0 * env(Cb) * wave(Kb)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        P = ndstockwell(IN, 60, np.ones(5), 0.25 * np.ones(5))
    for Cen, K in ((Ca, Ka), (Cb, Kb)):
        Got = np.array([P['F%d' % (d + 1)][Cen] * Shape[d] for d in range(5)])
        assert np.allclose(Got, K) or np.allclose(Got, -K), 'wavevector at centre %s: got %s, true %s' % (Cen, Got, K)
