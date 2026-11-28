"""Regression tests for nph_ndst.py (faithful port) and ndstockwell, against saved
references.

1. nph_ndst.py against MATLAB nph_ndst.m: every case in
       <NDST_REF_DIR>/nph_ndst_reference.mat  (made by matlab/make_nph_ndst_reference.m)
   60 random 1-4-D synthetic cases, 50 HIRDLS/SABER profiles and 4 AIRS cases
   (2007-01-01). Tolerances, relative to the maximum |MATLAB value| of each field:
       scales, freqs, allgws, IN        1e-12  (exact in principle)
       A, HA, HR, BoostFactor, ST       1e-5   (single-precision voices, round-off
                                                ~1e-7)
       C, R, F1..F4                     take the value of the strongest voice, so they
                                        may differ at near-tie points; allowed only
                                        where A agrees to 1e-5
   NaN patterns and shapes must match exactly. Errors must happen in both or neither.
   A few cases are expected to fail (KNOWN_FAILURES below): MATLAB's sort-based Hilbert
   mask depends on exact ties in |imag(F)|, and numpy's FFT does not tie at exactly the
   same places (see docs/validation.md, change A1).

2. ndstockwell against its own saved outputs on the same inputs:
       <NDST_REF_DIR>/ndstockwell_reference.npz  (made by make_ndstockwell_reference.py)
   Bit-for-bit by default. Results may differ in the last bits between numpy/scipy
   versions or machines; if so, set the environment variable NDST_TOLERANCE (e.g. 1e-6)
   to accept relative differences up to that size (shapes and NaN patterns must still
   match exactly). A difference is not necessarily a bug: if a change was intended,
   check the reported differences, then remake the reference.

The reference files are not in the repository. Set the environment variable
NDST_REF_DIR to the folder holding them; each part skips (does not pass) if its
reference file is absent or NDST_REF_DIR is not set.

Run (about 30 s), from the repository folder:
    NDST_REF_DIR=<folder> pytest tests/test_nph_ndst_regression.py

Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/11/24

change log:
  2026/11/24 [Claude] created
  2026/11/28 [Claude] nph_ndst_v2 renamed ndstockwell; reference file name unchanged
  2026/11/28 [Claude] PEP 8 names; references found through NDST_REF_DIR only;
                      reference renamed ndstockwell_reference.npz
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from ndstockwell import ndstockwell
from nph_ndst import nph_ndst

_REF_DIR = os.environ.get("NDST_REF_DIR")
REF_DIR = Path(_REF_DIR) if _REF_DIR else None
MATLAB_REF = REF_DIR / "nph_ndst_reference.mat" if REF_DIR else None
NDST_REF = REF_DIR / "ndstockwell_reference.npz" if REF_DIR else None
SKIP = {"Options", "point_spacing", "c", "AmplitudeBoosting", "GuidedFourierMode"}
EXACT = {"scales", "freqs", "allgws", "IN"}
SELECTION = {"C", "R", "F1", "F2", "F3", "F4"}
# cases where the faithful port is expected to differ from MATLAB (marked xfail;
# XPASS if they start agreeing)
_TIE = (
    "MATLAB's single spectrum has imag exactly 0 at the pair (45,45)/(45,90) "
    "(0-based), numpy's does not, so MATLAB's imag==0 tests treat that pair as "
    "self-paired (allgws and mask); fixed by A1 in ndstockwell"
)
KNOWN_FAILURES = {"airs_g001_2d": _TIE, "airs_g001_2dfull": _TIE}


# ---------------------------------------------------------------------------------
# reading the MATLAB reference
# ---------------------------------------------------------------------------------
def load_cases():
    """List of (name, data, args, matlab_out, matlab_err). Empty if the reference is
    absent."""
    if MATLAB_REF is None or not MATLAB_REF.exists():
        return []
    ref = scipy.io.loadmat(MATLAB_REF, simplify_cells=True)
    cases = ref["Cases"] if isinstance(ref["Cases"], list) else [ref["Cases"]]
    return [case_args(c) for c in cases]


def case_args(c):
    """Rebuild the Python call from one MATLAB case struct (simplify_cells squeezes
    arrays, so shapes are restored from INSize and the number of dimensions)."""
    size = tuple(int(n) for n in np.atleast_1d(c["INSize"]))
    data = np.asarray(c["IN"]).reshape(size, order="F")  # MATLAB is column-major
    n_dims = int(np.sum(np.array(size) > 1))
    if c["Fmt"] == "cell":
        scales = [
            np.atleast_1d(np.asarray(c["S%d" % k], float))
            for k in range(1, int(c["NCell"]) + 1)
        ]
    else:
        scales = np.asarray(c["Scales"], float)
        if scales.size > 1:
            scales = scales.reshape(n_dims, -1) if n_dims > 1 else scales.ravel()
        else:
            scales = float(scales)  # scalar: guided mode
    args = [scales, c["PS"], c["C"]]
    if int(c["NOpts"]) > 0:
        args += [c["Opts"]] if isinstance(c["Opts"], str) else list(c["Opts"])
    if np.size(c["MinWL"]) > 0:
        args += ["minwavelengths", c["MinWL"], "maxwavelengths", c["MaxWL"]]
    # MATLAB '' loads as an empty array
    err = c["Err"] if isinstance(c["Err"], str) else ""
    return c["Name"], data, args, c["Out"], err


CASES = load_cases()


def run(fn, data, args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return fn(data, *args), ""
        except Exception as e:
            return None, repr(e)


def as_array(x):
    """Field value as one complex array; cell outputs (lists) are concatenated."""
    is_cell = isinstance(x, np.ndarray) and x.dtype == object
    if isinstance(x, (list, tuple)) or is_cell:
        return np.concatenate(
            [np.atleast_1d(np.asarray(v, dtype=complex)).ravel() for v in x]
        )
    return np.squeeze(np.asarray(x, dtype=complex))


# ---------------------------------------------------------------------------------
# 1. faithful port against MATLAB
# ---------------------------------------------------------------------------------
def compare_to_matlab(st_matlab, st_python):
    """List of failure messages (empty = pass)."""
    fail, diffs = [], {}
    for k in st_matlab:
        if k in SKIP:
            continue
        if k not in st_python:
            fail.append("%s missing" % k)
            continue
        m, p = as_array(st_matlab[k]), as_array(st_python[k])
        if m.size == 0 and p.size == 0:
            continue
        if m.shape != p.shape:
            fail.append("%s shape %s vs %s" % (k, m.shape, p.shape))
            continue
        if np.any(np.isnan(m) != np.isnan(p)):
            n_bad = np.sum(np.isnan(m) != np.isnan(p))
            fail.append("%s NaN pattern differs at %d points" % (k, n_bad))
            continue
        ok = ~np.isnan(m)
        d = np.zeros(m.shape)
        d[ok] = np.abs(m[ok] - p[ok])
        scale = np.max(np.abs(m[ok])) if np.any(ok) else 0.0
        rel = np.max(d) / scale if scale > 0 else (np.max(d) if d.size else 0.0)
        diffs[k] = (d, scale)
        if k not in SELECTION and rel > (1e-12 if k in EXACT else 1e-5):
            fail.append("%s differs by %.1e of its maximum" % (k, rel))
    sel = None
    for k in SELECTION & diffs.keys():
        d, scale = diffs[k]
        bad = d.ravel() > 1e-4 * scale
        sel = bad if sel is None else (sel | bad)
    if sel is not None and np.any(sel):
        d_a, scale_a = diffs.get("A", (None, None))
        if d_a is None or np.any(d_a.ravel()[sel] > 1e-5 * scale_a):
            fail.append("C/R/F differ at %d points where A differs too" % np.sum(sel))
    return fail


_NO_DIR = "NDST_REF_DIR not set"


@pytest.mark.skipif(
    not CASES,
    reason=("MATLAB reference %s not found" % MATLAB_REF) if REF_DIR else _NO_DIR,
)
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_faithful_port_matches_matlab(case):
    name, data, args, st_matlab, err_matlab = case
    if name in KNOWN_FAILURES:
        pytest.xfail(KNOWN_FAILURES[name])
    st_python, err_python = run(nph_ndst, data, args)
    if err_matlab or err_python:
        assert err_matlab and err_python, "error in only one: MATLAB %r, Python %r" % (
            err_matlab,
            err_python,
        )
        return
    fail = compare_to_matlab(st_matlab, st_python)
    assert not fail, "; ".join(fail)


# ---------------------------------------------------------------------------------
# 2. ndstockwell against its own saved outputs
# ---------------------------------------------------------------------------------
def flatten(st):
    """ndstockwell output dict -> {key: array}; cell (list) fields become key/0,
    key/1, ..."""
    out = {}
    for k, v in st.items():
        if k in SKIP:
            continue
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                out["%s/%d" % (k, i)] = np.asarray(x)
        else:
            out[k] = np.asarray(v)
    return out


SAVED = None
if NDST_REF is not None and NDST_REF.exists():
    with np.load(NDST_REF, allow_pickle=False) as z:
        SAVED = {k: z[k] for k in z.files}


@pytest.mark.skipif(
    SAVED is None,
    reason=("reference %s not found" % NDST_REF) if REF_DIR else _NO_DIR,
)
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_ndstockwell_matches_saved(case):
    name, data, args = case[:3]
    tol = float(os.environ.get("NDST_TOLERANCE", "0"))
    prefix = name + "/"
    saved = {k[len(prefix) :]: v for k, v in SAVED.items() if k.startswith(prefix)}
    st, err = run(ndstockwell, data, args)
    saved_err = str(saved.pop("_error", ""))
    assert err == saved_err, "error now %r, saved %r" % (err, saved_err)
    if err:
        return
    now = flatten(st)
    assert set(now) == set(saved), "fields differ: %s" % sorted(set(now) ^ set(saved))
    fail = []
    for k in sorted(now):
        a, b = now[k], saved[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            fail.append(
                "%s shape/type %s %s vs %s %s" % (k, a.shape, a.dtype, b.shape, b.dtype)
            )
            continue
        if np.array_equal(a, b, equal_nan=True):
            continue
        if tol == 0 or np.any(np.isnan(a) != np.isnan(b)):
            fail.append("%s not identical" % k)
            continue
        ok = ~np.isnan(b)
        rel = np.max(np.abs(a[ok] - b[ok])) / max(np.max(np.abs(b[ok])), 1e-300)
        if rel > tol:
            fail.append("%s differs by %.1e of its maximum" % (k, rel))
    assert not fail, "; ".join(fail)
