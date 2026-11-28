"""Regression tests for nph_ndst.py (faithful port) and ndstockwell.py, against saved references.

1. nph_ndst.py against MATLAB nph_ndst.m: every case in
       <LocalDataDir>/corwin/tests/nph_ndst_reference.mat     (made by make_nph_ndst_reference.m)
   60 random 1-4-D synthetic cases, 50 HIRDLS/SABER profiles and 4 AIRS cases (2007-01-01).
   Tolerances, relative to the maximum |MATLAB value| of each field:
       scales, freqs, allgws, IN                1e-12  (exact in principle)
       A, HA, HR, BoostFactor, ST               1e-5   (single-precision voices, round-off ~1e-7)
       C, R, F1..F4                             take the value of the strongest voice, so they may
                                                differ at near-tie points; allowed only where A
                                                agrees to 1e-5
   NaN patterns and shapes must match exactly. Errors must happen in both or neither.
   A few cases are expected to fail (KnownFailures below): MATLAB's sort-based Hilbert mask
   depends on exact ties in |imag(F)|, and numpy's FFT does not tie at exactly the same
   places (see ndstockwell.md, change A1).

2. ndstockwell.py against its own saved outputs on the same inputs:
       <LocalDataDir>/corwin/tests/nph_ndst_v2_reference.npz  (made by make_ndstockwell_reference.py; old name kept)
   Bit-for-bit by default. Results may differ in the last bits between numpy/scipy versions or
   machines; if so, set the environment variable NDST_TOLERANCE (e.g. 1e-6) to accept relative
   differences up to that size (shapes and NaN patterns must still match exactly).
   A difference is not necessarily a bug: if a change was intended, check the reported
   differences, then remake the v2 reference.

Each part skips (does not fail) if its reference file is absent.

Run (about 30 s):
    ~/.venvs/gw-analysis/bin/python -m pytest <this folder>/test_nph_ndst_regression.py

Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/11/24

change log:
  2026/11/24 [Claude] created
  2026/11/28 [Claude] nph_ndst_v2 renamed ndstockwell; reference file name unchanged
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io
from cjwtools.paths import local_data_dir

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the folder holding the code
from nph_ndst import nph_ndst          # noqa: E402
from ndstockwell import ndstockwell    # noqa: E402

RefDir = Path(os.environ.get('NDST_REF_DIR', local_data_dir() / 'corwin' / 'tests'))   # NDST_REF_DIR: other location
MatlabRef = RefDir / 'nph_ndst_reference.mat'
V2Ref = RefDir / 'nph_ndst_v2_reference.npz'   # (ndstockwell was nph_ndst_v2 until 2026-11-28)
Skip = {'Options', 'point_spacing', 'c', 'AmplitudeBoosting', 'GuidedFourierMode'}
Exact = {'scales', 'freqs', 'allgws', 'IN'}
Selection = {'C', 'R', 'F1', 'F2', 'F3', 'F4'}
# cases where the faithful port is expected to differ from MATLAB (marked xfail; XPASS if they start agreeing)
_Tie = ("MATLAB's single spectrum has imag exactly 0 at the pair (45,45)/(45,90) (0-based), numpy's does not, "
        "so MATLAB's imag==0 tests treat that pair as self-paired (allgws and mask); fixed by A1 in v2")
KnownFailures = {'airs_g001_2d': _Tie, 'airs_g001_2dfull': _Tie}


# ---------------------------------------------------------------------------------------------
# reading the MATLAB reference
# ---------------------------------------------------------------------------------------------
def load_cases():
    """List of (Name, IN, Args, MatlabOut, MatlabErr). Empty if the reference is absent."""
    if not MatlabRef.exists():
        return []
    R = scipy.io.loadmat(MatlabRef, simplify_cells=True)
    Cases = R['Cases'] if isinstance(R['Cases'], list) else [R['Cases']]
    return [case_args(c) for c in Cases]


def case_args(c):
    """Rebuild the Python call from one MATLAB case struct (simplify_cells squeezes arrays, so
    shapes are restored from INSize and the number of dimensions)."""
    Size = tuple(int(n) for n in np.atleast_1d(c['INSize']))
    IN = np.asarray(c['IN']).reshape(Size, order='F')          # MATLAB is column-major
    Type = int(np.sum(np.array(Size) > 1))
    if c['Fmt'] == 'cell':
        Sc = [np.atleast_1d(np.asarray(c['S%d' % k], float)) for k in range(1, int(c['NCell']) + 1)]
    else:
        Sc = np.asarray(c['Scales'], float)
        if Sc.size > 1:
            Sc = Sc.reshape(Type, -1) if Type > 1 else Sc.ravel()
        else:
            Sc = float(Sc)                                       # scalar: guided mode
    Args = [Sc, c['PS'], c['C']]
    if int(c['NOpts']) > 0:
        Args += [c['Opts']] if isinstance(c['Opts'], str) else list(c['Opts'])
    if np.size(c['MinWL']) > 0:
        Args += ['minwavelengths', c['MinWL'], 'maxwavelengths', c['MaxWL']]
    Err = c['Err'] if isinstance(c['Err'], str) else ''        # MATLAB '' loads as an empty array
    return c['Name'], IN, Args, c['Out'], Err


Cases = load_cases()


def run(Fn, IN, Args):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return Fn(IN, *Args), ''
        except Exception as E:
            return None, repr(E)


def as_array(X):
    """Field value as one complex array; cell outputs (lists) are concatenated."""
    if isinstance(X, (list, tuple)) or (isinstance(X, np.ndarray) and X.dtype == object):
        return np.concatenate([np.atleast_1d(np.asarray(x, dtype=complex)).ravel() for x in X])
    return np.squeeze(np.asarray(X, dtype=complex))


# ---------------------------------------------------------------------------------------------
# 1. faithful port against MATLAB
# ---------------------------------------------------------------------------------------------
def compare_to_matlab(STm, STp):
    """List of failure messages (empty = pass)."""
    Fail, Diffs = [], {}
    for k in STm:
        if k in Skip:
            continue
        if k not in STp:
            Fail.append('%s missing' % k); continue
        M, P = as_array(STm[k]), as_array(STp[k])
        if M.size == 0 and P.size == 0:
            continue
        if M.shape != P.shape:
            Fail.append('%s shape %s vs %s' % (k, M.shape, P.shape)); continue
        if np.any(np.isnan(M) != np.isnan(P)):
            Fail.append('%s NaN pattern differs at %d points' % (k, np.sum(np.isnan(M) != np.isnan(P)))); continue
        Ok = ~np.isnan(M)
        D = np.zeros(M.shape); D[Ok] = np.abs(M[Ok] - P[Ok])
        Scale = np.max(np.abs(M[Ok])) if np.any(Ok) else 0.0
        Rel = np.max(D) / Scale if Scale > 0 else (np.max(D) if D.size else 0.0)
        Diffs[k] = (D, Scale)
        if k not in Selection and Rel > (1e-12 if k in Exact else 1e-5):
            Fail.append('%s differs by %.1e of its maximum' % (k, Rel))
    Sel = None
    for k in Selection & Diffs.keys():
        D, Scale = Diffs[k]
        Bad = D.ravel() > 1e-4 * Scale
        Sel = Bad if Sel is None else (Sel | Bad)
    if Sel is not None and np.any(Sel):
        DA, ScaleA = Diffs.get('A', (None, None))
        if DA is None or np.any(DA.ravel()[Sel] > 1e-5 * ScaleA):
            Fail.append('C/R/F differ at %d points where A differs too' % np.sum(Sel))
    return Fail


@pytest.mark.skipif(not Cases, reason='MATLAB reference %s not found' % MatlabRef)
@pytest.mark.parametrize('Case', Cases, ids=[c[0] for c in Cases])
def test_faithful_port_matches_matlab(Case):
    Name, IN, Args, STm, ErrM = Case
    if Name in KnownFailures:
        pytest.xfail(KnownFailures[Name])
    STp, ErrP = run(nph_ndst, IN, Args)
    if ErrM or ErrP:
        assert ErrM and ErrP, 'error in only one: MATLAB %r, Python %r' % (ErrM, ErrP)
        return
    Fail = compare_to_matlab(STm, STp)
    assert not Fail, '; '.join(Fail)


# ---------------------------------------------------------------------------------------------
# 2. v2 against its own saved outputs
# ---------------------------------------------------------------------------------------------
def flatten(ST):
    """ndstockwell output dict -> {key: array}; cell (list) fields become key/0, key/1, ..."""
    Out = {}
    for k, v in ST.items():
        if k in Skip:
            continue
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                Out['%s/%d' % (k, i)] = np.asarray(x)
        else:
            Out[k] = np.asarray(v)
    return Out


V2 = None
if V2Ref.exists():
    with np.load(V2Ref, allow_pickle=False) as Z:
        V2 = {k: Z[k] for k in Z.files}


@pytest.mark.skipif(V2 is None, reason='v2 reference %s not found' % V2Ref)
@pytest.mark.parametrize('Case', Cases, ids=[c[0] for c in Cases])
def test_v2_matches_saved(Case):
    Name, IN, Args = Case[:3]
    Tol = float(os.environ.get('NDST_TOLERANCE', '0'))
    Saved = {k[len(Name) + 1:]: v for k, v in V2.items() if k.startswith(Name + '/')}
    ST, Err = run(ndstockwell, IN, Args)
    SavedErr = str(Saved.pop('_error', ''))
    assert Err == SavedErr, 'error now %r, saved %r' % (Err, SavedErr)
    if Err:
        return
    Now = flatten(ST)
    assert set(Now) == set(Saved), 'fields differ: %s' % sorted(set(Now) ^ set(Saved))
    Fail = []
    for k in sorted(Now):
        a, b = Now[k], Saved[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            Fail.append('%s shape/type %s %s vs %s %s' % (k, a.shape, a.dtype, b.shape, b.dtype)); continue
        if np.array_equal(a, b, equal_nan=True):
            continue
        if Tol == 0 or np.any(np.isnan(a) != np.isnan(b)):
            Fail.append('%s not identical' % k); continue
        Ok = ~np.isnan(b)
        Rel = np.max(np.abs(a[Ok] - b[Ok])) / max(np.max(np.abs(b[Ok])), 1e-300)
        if Rel > Tol:
            Fail.append('%s differs by %.1e of its maximum' % (k, Rel))
    assert not Fail, '; '.join(Fail)
