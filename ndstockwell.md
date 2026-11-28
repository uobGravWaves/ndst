# ndstockwell.py: N-D Stockwell transform (Python)

Corrected Python version of Neil Hindley's `nph_ndst.m` (MatlabFunctions/Personal/STransform, file
dated 2023/04/22). It takes input of any number of dimensions (MATLAB: 1-4).

- `nph_ndst.py` is the faithful port. It reproduces MATLAB, including its quirks, and is kept as the reference.
- `ndstockwell.py` is the corrected version described here. Use this for new work. It was called `nph_ndst_v2` until 2026-11-28; "v2" below means this version. Neil Hindley agreed changes A1, C1 and D1 (2026-11-27).

Python environment: `~/.venvs/gw-analysis` (numpy, scipy).

## Usage

```python
import sys
sys.path.insert(0, '/u/f/cw785/Code/20261123NdstPort')
from ndstockwell import ndstockwell

ST = ndstockwell(IN)                                   # all defaults
ST = ndstockwell(IN, scales, point_spacing, c)         # usual call
ST = ndstockwell(IN, 1000, [13.5, 18, 3], [0.25, 0.25, 0.25])                    # 3-D guided, as gwanalyse_airs_3d
ST = ndstockwell(Tp, np.arange(1, NLev // 2 + 1), dz, 1,
                 'minwavelengths', 4, 'maxwavelengths', 30)                       # 1-D, as gwanalyse_limb
ST = ndstockwell(IN, [np.arange(-15, 16), np.arange(1, 16)], [13.5, 18], [0.25, 0.25], 'full')   # 2-D, all combinations
```

## Inputs

| Argument | Meaning | Default |
|---|---|---|
| `IN` | numpy array with N ≥ 1 non-singleton dimensions. Singleton dimensions are squeezed out; 1-D input becomes a 1 x n row; integer input is converted to float64. | required |
| `scales` | **scalar M**: guided Fourier mode, which analyses the M strongest Fourier components (pairs) of `IN`; not available for 1-D. **N x M array**: M explicit scale combinations, one per column (for 1-D a plain 1-D array of M scales). **list of N arrays** (MATLAB cell): every combination of the per-dimension scales; the arrays are sorted, truncated to integers, made unique, and zeros are removed. A scale is the number of wave cycles across the whole dimension. A Python list is always the cell format, so pass a numpy array for 1-D numeric scales. | `[-15..15, ..., -15..15, 1..15]` (cell format) |
| `point_spacing` | length N: physical spacing of points in each dimension | ones |
| `c` | length N: Gaussian window parameter (smaller c: narrower in wavenumber, wider in space) | 0.25 each |
| options | strings, case-insensitive: `'full'` (return every voice), `'noboost'` (no amplitude boosting), `'nozeromean'` (do not remove the mean first), plus the pairs `'minwavelengths', [..]` and `'maxwavelengths', [..]` (length N, physical units, absolute values; scalar and N x M scale formats only) | |

Numeric arguments are taken in order (scales, point_spacing, c). Option strings may come anywhere.

**Defaults above 3-D:** with cell scales the number of combinations is the product of the list lengths. The
defaults give 31^(N-1) x 15 combinations, about 14,000 in 3-D and 14 million in 5-D, each needing one N-D
inverse FFT. Use guided mode or explicit scales for N ≥ 3.

## Outputs (dict, MATLAB field names)

N = number of dimensions, sz = their sizes, M = number of scale combinations.

| Field | Type, shape | Meaning |
|---|---|---|
| `C` | complex64, sz (1 x n for 1-D) | at each point, the voice with the largest absolute value (boosted if boosting is on) |
| `A`, `R` | float32, sz | abs and real part of `C` |
| `F1` ... `FN` | float32, sz | frequency of that voice in each dimension, in cycles per unit of `point_spacing` (signed) |
| `HA`, `HR` | float32, sz | abs and real part of the ST-filtered Hilbert transform: the input filtered by the envelope of all the windows used (`allgws`), as an analytic signal |
| `ST` | complex64 | every voice, if `'full'` (always for 1-D). Shape: `[sz..., M]` for scalar or N x M scales, `[sz..., M1, ..., MN]` for cell scales, `M x n` for 1-D |
| `freqs` | N x M array, or list of N arrays (cell) | frequency of each scale |
| `scales` | as above | scales actually used, after removing zero scales and applying the wavelength limits |
| `allgws` | float64, sz | the maximum Gaussian window over all scales, normalised to 1, in FFT order (unshifted); set to 1 at the self-paired coefficients |
| `BoostFactor` | float32, sz | abs(boosted `C`) / abs(unboosted `C`); only when boosting is on |
| `IN`, `point_spacing`, `c` | | input (squeezed, mean not removed) and parameters |
| `AmplitudeBoosting`, `GuidedFourierMode` | 0/1 | flags |
| `Options` | list of str | option strings given, if any |

Precision follows MATLAB: the FFT is computed in the input precision and then cast to single, so the voices and
outputs are single precision.

**Sign convention:** each voice is built from one half of the spectrum, chosen by index. Of each pair (k, -k),
the coefficient with the lower column-major (MATLAB) linear index is kept. That is the half with a positive
last-dimension wavenumber, with ties broken on the earlier dimensions. A plane wave cos(k·x) then gives a voice
of about A·exp(+i k·x), whose phase increases along x in the direction of the positive frequencies in `freqs`.

## Changes from nph_ndst.m (and nph_ndst.py)

| | Change | Effect on results |
|---|---|---|
| A1 | The Hilbert mask is built from index geometry: k is paired with -k by position, the lower linear index gets 2, its partner 0, and self-paired coefficients get 1. The original paired coefficients by sorting the absolute imaginary part of the single-precision spectrum. When different pairs had exactly equal values (common in large single-precision spectra) the sort interleaved them and some pairs kept the wrong half. The same rule is now used for `allgws` (1 at self-paired coefficients, not wherever imag = 0), for guided-mode pair selection, and for symmetric (real-spectrum) input, which no longer needs a special case. | Changed only where the old mask was wrong. AIRS 3-D test granules: about 70 of 85,000 pairs per granule were mis-assigned, changing A by up to 2% and BoostFactor by up to 6% (relative to the field maximum). HIRDLS and SABER: no change. |
| B1 | Precision unchanged (single). | none |
| C1 | 1-D `ST` is the plain transpose of the voices. MATLAB's `'` also conjugated them, giving the opposite phase sign to `freqs` and to the N-D output. | 1-D `ST` is now the conjugate of the old one. Everything else for 1-D is unchanged. Note for any port of gwanalyse_limb: its line 446 (`FullST = ST.ST'`) and line 523 (co-spectrum `ST.ST .* conj(PairST.ST)`) were written against the conjugated output. |
| D1 | Boosting stays on by default for 1-D. The code's behaviour is kept, and this documentation now matches it; the MATLAB header said off. | none |
| E1 | `scales`, `point_spacing` and `c` are optional. The values after `'min/maxwavelengths'` are no longer mistaken for numeric arguments, and option strings no longer shift argument positions. MATLAB failed with fewer than three arguments. | new calls now work; existing calls are unchanged |
| G | Any number of dimensions (MATLAB: 1-4). | new capability |

Edge case: for all-zero input, guided mode now returns M zero-amplitude scales instead of none, and `HA` is 0 rather than NaN.

## Validation (2026-11-24, eepc-0184, MATLAB R2024b Update 6, Python gw-analysis)

1. **Faithful port against MATLAB `nph_ndst.m`** (2026-11-23 overnight): 84,643 comparisons. All 83,519 HIRDLS
   and SABER profiles agree. The 23 AIRS and 11 synthetic failures go away once both sides use the A1
   mask, apart from the tolerance artefacts listed under item 2.
2. **v2 against MATLAB `nph_ndst.m` with the same fixes applied** (a patched copy used only as a test
   reference): 500 random synthetic 1-4-D cases, plus every HIRDLS and SABER profile and every 10th AIRS
   granule (3-D, 2-D, 2-D full) on 2007-01-01, 04-01, 07-01 and 10-01, giving 28,515 comparisons.
   - **Real data:** 0 failures.
   - **Synthetic:** 6 failures, all tolerance artefacts. 5 single-precision inputs differ on `IN` by about
     2e-7, because MATLAB and numpy round the single-precision mean differently. One case has BoostFactor at
     1.7e-5, just over tolerance.
   - **Tolerances:** scales, freqs, allgws and IN 1e-12; A, HA, HR, BoostFactor and ST 1e-5 relative to the
     field maximum. C, R and F may differ only at near-tie pixels, where A agrees to 1e-5.
3. **v2 against the faithful port:**
   - **HIRDLS and SABER (27,807 profiles):** every field is bit-identical except 1-D `ST`, which is exactly the
     conjugate (C1).
   - **AIRS 3-D:** all 96 granules change, with A up to 2.1% and HA up to 3.4% of the field maximum (A1).
   - **AIRS 2-D:** 47 of 96 granules change.
4. **Known answers:**
   - The 1-D mask equals `scipy.signal.hilbert`'s.
   - The real part of the analytic signal returns the input, to 1e-15, for 1-D to 6-D shapes.
   - For a 1-D cosine, the phase of `ST` increases at +freq and HA equals the amplitude.
   - For two sines whose coefficients tie exactly, v2's HA equals the true Hilbert envelope; v1's was 100% wrong.
   - A symmetric 2-D plane wave gives HA = amplitude.
   - Default and optional-argument forms give identical results to the explicit calls.
5. **5-D and 6-D** (no MATLAB reference exists):
   - **Reference:** an independent brute-force implementation, which first agreed with v2 in 2-4-D to 5e-7.
   - **Agreement with v2:** to 5e-7 for vector, cell and guided scales, wavelength limits, boosting, `'full'`
     and float32 input.
   - **5-D plane wave:** HA = A = amplitude to 1e-6, and the correct wavevector is found.
   - **Two separated 5-D packets:** each packet's wavevector is recovered at its centre.
   - **Speed:** a 2.8M-point 5-D array with 60 guided scales takes 18 s.

The validation scripts themselves were throwaway. A permanent, smaller test set is kept in `Tests/`
(see below).

## Tests (`Tests/`)

| File | What it does |
|---|---|
| `test_ndstockwell_known.py` | Known-answer and brute-force N-D (2-D to 6-D) checks of v2, as in items 4 and 5 above. Needs no data. About 40 s. |
| `test_nph_ndst_regression.py` | (1) `nph_ndst.py` against MATLAB `nph_ndst.m` outputs (tolerances as in item 2). (2) `ndstockwell.py` against its own saved outputs, bit-for-bit (set `NDST_TOLERANCE` to allow last-bit differences after a numpy/scipy update). Each part skips if its reference file is missing. About 20 s. |
| `make_nph_ndst_reference.m` | Makes `<LocalDataDir>/corwin/tests/nph_ndst_reference.mat` (15 MB) with the original MATLAB function on 114 fixed cases: 60 random synthetic 1-4-D, 25 HIRDLS and 25 SABER profiles, and 4 AIRS cases, all from 2007-01-01. |
| `make_ndstockwell_reference.py` | Makes `<LocalDataDir>/corwin/tests/nph_ndst_v2_reference.npz` (old name kept) (15 MB) by running v2 on the same inputs. Remake it after an intended change to v2, once the reported differences have been checked. |

Both make scripts refuse to overwrite an existing reference.

Run all the tests:

```
~/.venvs/gw-analysis/bin/python -m pytest ~/Code/20261123NdstPort/Tests
```

Result on 2026-11-24 (eepc-0184, MATLAB R2024b Update 6): 290 passed, 2 expected failures. The expected
failures are `airs_g001_2d` and `airs_g001_2dfull` for the faithful port. There, MATLAB's single-precision
spectrum has an imaginary part of exactly 0 at one pair and numpy's does not. The original's `imag == 0` tests
therefore treat that pair differently in the two languages. This is the fragility that A1 removes.
