# Changes from MATLAB and validation

`ndst` is a corrected Python version of N. P. Hindley's MATLAB `nph_ndst.m`
(file dated 2023/04/22). The faithful port `tests/nph_ndst.py` reproduces the MATLAB
function, quirks included, and is kept only as a test reference. `ndst` was
called `nph_ndst_v2` until 2026-11-28; "v2" below means this version, "v1" the
original. N. P. Hindley agreed changes A1, C1 and D1 (2026-11-27).

## Changes from nph_ndst.m (and the faithful port)

| | Change | Effect on results |
|---|---|---|
| A1 | The Hilbert mask is built from index geometry: k is paired with -k by position, the lower linear index gets 2, its partner 0, and self-paired coefficients get 1. The original paired coefficients by sorting the absolute imaginary part of the single-precision spectrum. When different pairs had exactly equal values (common in large single-precision spectra) the sort interleaved them and some pairs kept the wrong half. The same rule is now used for `allgws` (1 at self-paired coefficients, not wherever imag = 0), for guided-mode pair selection, and for symmetric (real-spectrum) input, which no longer needs a special case. | Changed only where the old mask was wrong. AIRS 3-D test granules: about 70 of 85,000 pairs per granule were mis-assigned, changing A by up to 2% and BoostFactor by up to 6% (relative to the field maximum). HIRDLS and SABER: rare; 2 of 55,611 SG- and Hindley23-detrended profiles change (HA by up to 2.6%, item 6 below). |
| B1 | Precision unchanged (single). | none |
| C1 | 1-D `ST` is the plain transpose of the voices. MATLAB's `'` also conjugated them, giving the opposite phase sign to `freqs` and to the N-D output. | 1-D `ST` is now the conjugate of the old one. Everything else for 1-D is unchanged. Note for any port of gwanalyse_limb: its line 446 (`FullST = ST.ST'`) and line 523 (co-spectrum `ST.ST .* conj(PairST.ST)`) were written against the conjugated output. |
| D1 | Boosting stays on by default for 1-D. The code's behaviour is kept, and this documentation now matches it; the MATLAB header said off. | none |
| E1 | `scales`, `point_spacing` and `c` are optional. The values after `'min/maxwavelengths'` are no longer mistaken for numeric arguments, and option strings no longer shift argument positions. MATLAB failed with fewer than three arguments. | new calls now work; existing calls are unchanged |
| G | Any number of dimensions (MATLAB: 1-4). | new capability |

Edge case: for all-zero input, guided mode now returns M zero-amplitude scales instead
of none, and `HA` is 0 rather than NaN.

## Validation (2026-11-24; MATLAB R2024b Update 6; Python 3.12.4, numpy 2.5.4, scipy 1.18.1)

1. **Faithful port against MATLAB `nph_ndst.m`** (2026-11-23 overnight): 84,643
   comparisons. All 83,519 HIRDLS and SABER profiles agree. The 23 AIRS and 11
   synthetic failures go away once both sides use the A1 mask, apart from the
   tolerance artefacts listed under item 2.
2. **v2 against MATLAB `nph_ndst.m` with the same fixes applied** (a patched copy used
   only as a test reference): 500 random synthetic 1-4-D cases, plus every HIRDLS and
   SABER profile and every 10th AIRS granule (3-D, 2-D, 2-D full) on 2007-01-01,
   04-01, 07-01 and 10-01, giving 28,515 comparisons.
   - **Real data:** 0 failures.
   - **Synthetic:** 6 failures, all tolerance artefacts. 5 single-precision inputs
     differ on `IN` by about 2e-7, because MATLAB and numpy round the
     single-precision mean differently. One case has BoostFactor at 1.7e-5, just over
     tolerance.
   - **Tolerances:** scales, freqs, allgws and IN 1e-12; A, HA, HR, BoostFactor and ST
     1e-5 relative to the field maximum. C, R and F may differ only at near-tie
     pixels, where A agrees to 1e-5.
3. **v2 against the faithful port:**
   - **HIRDLS and SABER (27,807 profiles):** every field is bit-identical except 1-D
     `ST`, which is exactly the conjugate (C1).
   - **AIRS 3-D:** all 96 granules change, with A up to 2.1% and HA up to 3.4% of the
     field maximum (A1).
   - **AIRS 2-D:** 47 of 96 granules change.
4. **Known answers:**
   - The 1-D mask equals `scipy.signal.hilbert`'s.
   - The real part of the analytic signal returns the input, to 1e-15, for 1-D to 6-D
     shapes.
   - For a 1-D cosine, the phase of `ST` increases at +freq and HA equals the
     amplitude.
   - For two sines whose coefficients tie exactly, v2's HA equals the true Hilbert
     envelope; v1's was 100% wrong.
   - A symmetric 2-D plane wave gives HA = amplitude.
   - Default and optional-argument forms give identical results to the explicit calls.
5. **5-D and 6-D** (no MATLAB reference exists):
   - **Reference:** an independent brute-force implementation, which first agreed with
     v2 in 2-4-D to 5e-7.
   - **Agreement with v2:** to 5e-7 for vector, cell and guided scales, wavelength
     limits, boosting, `'full'` and float32 input.
   - **5-D plane wave:** HA = A = amplitude to 1e-6, and the correct wavevector is
     found.
   - **Two separated 5-D packets:** each packet's wavevector is recovered at its
     centre.
   - **Speed:** a 2.8M-point 5-D array with 60 guided scales takes 18 s.

6. **Detrended limb data, as used for gravity-wave analysis** (2026-11-28; MATLAB
   R2024b Update 6, `nph_ndst.m` dated 2023-04-22, md5 148c759b; Python 3.12.4,
   numpy 2.5.5, scipy 1.18.1). HIRDLS and SABER on 2007-01-01, 04-01, 07-01 and
   10-01, loaded with `get_limbsounders` and detrended two ways with
   `gwanalyse_limb`'s own functions and default settings:
   - **Savitzky-Golay:** order 2, 18 km frame, on the 18-60 km, 0.5 km grid.
   - **Hindley23:** the precomputed planetary-wave residuals (`GetHindleyPWs`), with
     its outlier removal.

   Each profile was then transformed as `gwanalyse_limb` does it: missing levels set
   to 0, 20 zeros at each end, scales `1:NLevs/2`, mean dz, c = 1. In total 55,611
   profiles were compared on every output field, including the padding; the full
   `ST` was compared for every 10th profile (5,570).
   - **Inputs:** `gwanalyse_limb` itself (`Analysis` 1) gives identical A and Tp from
     the same inputs in all 16 cases (difference 0 at 4.7 million levels, same NaN
     pattern). So the inputs are exactly what `gwanalyse_limb` transforms.
   - **Faithful port against MATLAB:** all 55,611 profiles agree (A, HA, HR,
     BoostFactor, ST at most 7.5e-7 of the field maximum; allgws 1.1e-16; C and F1
     differ only at near-ties where A agrees).
   - **v2 against MATLAB:** agrees on 55,609 profiles to the same tolerances. v2's 1-D
     `ST` equals the conjugate of MATLAB's (C1) to 4.1e-7. The two exceptions
     (HIRDLS SG 2007-07-01 profile 4383: A 1.0%, HA 2.6%, BoostFactor 2.0%; SABER SG
     2007-07-01 profile 388: HA 1.2%) are A1. In each, two different conjugate pairs
     (k = 40 and 32; k = 46 and 43) have exactly equal |imag F| in single precision,
     and the sort-based mask keeps the wrong half of one pair. Against
     `scipy.signal.hilbert`, v2's mask gives the analytic signal to 4e-16, the old
     mask only to 1.5-2.8% of the signal maximum.
   - **v2 against the faithful port:** bit-identical on every field except 1-D `ST`
     (conjugate, C1) and those two profiles.

The validation scripts were not kept in the repository. A permanent, smaller test set
is kept in `tests/` (see below).

**2026-11-28, packaging:** the move to `src/ndst/`, the PEP 8 renaming of the
code and tests, and the reference rename left every output bit-identical: the
reference remade with the moved code equals the 2026-11-24 one in all 1,445 arrays,
and the renamed code reproduces it exactly (114 cases, zero tolerance).

## Tests (`tests/`)

| File | What it does |
|---|---|
| `test_ndst_known.py` | Known-answer and brute-force N-D (2-D to 6-D) checks, as in items 4 and 5 above. Needs no data. 10-40 s, depending on the machine. |
| `test_nph_ndst_regression.py` | (1) The faithful port against MATLAB `nph_ndst.m` outputs (tolerances as in item 2). (2) `ndst` against its own saved outputs, bit-for-bit (set `NDST_TOLERANCE` to allow last-bit differences after a numpy/scipy update). Each part skips if its reference file is missing. About 20 s. |
| `nph_ndst.py` | The faithful port of `nph_ndst.m` (MATLAB names and layout kept, for line-by-line comparison), used by the regression test. |
| `matlab/make_nph_ndst_reference.m` | Makes `nph_ndst_reference.mat` (15 MB) with the original MATLAB function on 114 fixed cases: 60 random synthetic 1-4-D, 25 HIRDLS and 25 SABER profiles, and 4 AIRS cases, all from 2007-01-01. |
| `make_ndst_reference.py` | Makes `ndst_reference.npz` (15 MB) by running `ndst` on the same inputs. Remake it after an intended change, once the reported differences have been checked. |

The reference files are not in the repository, and the package bundles no data
files. The MATLAB script reads its real-data inputs (HIRDLS and SABER profiles and
AIRS granules 1 and 121, all of 2007-01-01) from the group's local data store
(`LocalDataDir`, with `~/Code/MatlabFunctions` on the path); the synthetic cases are
generated with a fixed seed. Set the environment variable
`NDST_REF_DIR` to the folder holding them; without it the regression tests skip (a
skip is not a pass). Both make scripts refuse to overwrite an existing reference.

Run all the tests from the repository folder:

```bash
NDST_REF_DIR=<folder with the references> pytest
```

Result on 2026-11-24 (MATLAB R2024b Update 6): 290 passed, 2 expected failures; the
same on 2026-11-28 after packaging (Python 3.12.4, numpy 2.5.5, scipy 1.18.1). The
expected failures are `airs_g001_2d` and `airs_g001_2dfull` for the faithful port.
There, MATLAB's single-precision spectrum has an imaginary part of exactly 0 at one
pair and numpy's does not. The original's `imag == 0` tests therefore treat that pair
differently in the two languages. This is the fragility that A1 removes.
