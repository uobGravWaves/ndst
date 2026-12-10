# Using ndst

The function's own docstring (`help(ndst)`) is the reference; this page adds
detail and examples.

## Usage

```python
import numpy as np
from ndst import ndst

st = ndst(data)                                   # all defaults
st = ndst(data, scales, point_spacing, c)         # usual call
st = ndst(data, 1000, [13.5, 18, 3], [0.25, 0.25, 0.25])  # 3-D guided, as gwanalyse_airs_3d
st = ndst(tp, np.arange(1, n_lev // 2 + 1), dz, 1,
          "minwavelengths", 4, "maxwavelengths", 30)      # 1-D, as gwanalyse_limb
st = ndst(data, [np.arange(-15, 16), np.arange(1, 16)], [13.5, 18],
          [0.25, 0.25], "full")                           # 2-D, all combinations
```

`data`, `scales`, `point_spacing`, `c`, `tp` (a temperature-perturbation profile),
`n_lev` (its length) and `dz` (its level spacing, km) stand for your own values; the
README has a self-contained example.

## Inputs

| Argument | Meaning | Default |
|---|---|---|
| `data` | numpy array with N ≥ 1 non-singleton dimensions. Singleton dimensions are squeezed out; 1-D input becomes a 1 x n row; integer input is converted to float64. | required |
| `scales` | **scalar M**: guided Fourier mode, which analyses the M strongest Fourier components (pairs) of `data`; not available for 1-D. **N x M array**: M explicit scale combinations, one per column (for 1-D a plain 1-D array of M scales). **list of N arrays** (MATLAB cell): every combination of the per-dimension scales; the arrays are sorted, truncated to integers, made unique, and zeros are removed. A scale is the number of wave cycles across the whole dimension. A Python list is always the cell format, so pass a numpy array for 1-D numeric scales. | `[-15..15, ..., -15..15, 1..15]` (cell format) |
| `point_spacing` | length N: physical spacing of points in each dimension | ones |
| `c` | length N: Gaussian window parameter (smaller c: narrower in wavenumber, wider in space; [Hindley et al., 2016](https://doi.org/10.5194/amt-9-2545-2016), Sect. 2.2). For scale s the window is exp(-2π²(c/s)²(k-s)²) plus its mirror at -s, with k the scale coordinate of each FFT element: a Gaussian with standard deviation abs(s)/(2πc) in scale units, not a FWHM (code: `_core.py`, step 4) | 0.25 each |
| options | strings, case-insensitive: `'full'` (return every voice), `'noboost'` (no amplitude boosting), `'nozeromean'` (do not remove the mean first), plus the pairs `'minwavelengths', [..]` and `'maxwavelengths', [..]` (length N, physical units, absolute values; scalar and N x M scale formats only) and `'zeroscales', [..]` (length N booleans; see below) | |

Numeric arguments are taken in order (scales, point_spacing, c). Option strings may
come anywhere.

**Defaults above 3-D:** with cell scales the number of combinations is the product of
the list lengths. The defaults give 31^(N-1) x 15 combinations, about 14,000 in 3-D
and 14 million in 5-D, each needing one N-D inverse FFT. Use guided mode or explicit
scales for N ≥ 3.

## Outputs (dict, MATLAB field names)

N = number of dimensions, sz = their sizes (1 x n for 1-D), M = number of scale
combinations.

| Field | Type, shape | Meaning |
|---|---|---|
| `C` | complex64, sz | at each point, the voice with the largest absolute value (boosted if boosting is on) |
| `A`, `R` | float32, sz | abs and real part of `C` |
| `F1` ... `FN` | float32, sz | frequency of that voice in each dimension, in cycles per unit of `point_spacing` (signed) |
| `HA`, `HR` | float32, sz | abs and real part of the ST-filtered Hilbert transform: the input filtered by the envelope of all the windows used (`allgws`), as an analytic signal |
| `ST` | complex64 | every voice, if `'full'` (always for 1-D). Shape: `[sz..., M]` for scalar or N x M scales, `[sz..., M1, ..., MN]` for cell scales, `M x n` for 1-D |
| `freqs` | N x M array, or list of N arrays (cell) | frequency of each scale |
| `scales` | as above | scales actually used, after removing zero scales and applying the wavelength limits |
| `allgws` | float64, sz | the maximum Gaussian window over all scales, normalised to 1, in FFT order (unshifted); set to 1 at the self-paired coefficients |
| `BoostFactor` | float32, sz | abs(boosted `C`) / abs(unboosted `C`); only when boosting is on |
| `IN`, `point_spacing`, `c` | | input (squeezed; mean not removed, except in guided mode, where it has been removed once, as in MATLAB) and parameters |
| `AmplitudeBoosting`, `GuidedFourierMode` | 0/1 | flags |
| `Options` | list of str | option strings given, if any |

Precision follows MATLAB: the FFT is computed in the input precision and then cast to
single, so the voices and outputs are single precision.

**Sign convention:** each voice is built from one half of the spectrum, chosen by
index. Of each pair (k, -k), the coefficient with the lower column-major (MATLAB)
linear index is kept. That is the half with a positive last-dimension wavenumber,
with ties broken on the earlier dimensions. A plane wave cos(k·x) then gives a voice
of about A·exp(+i k·x), whose phase increases along x in the direction of the
positive frequencies in `freqs`.

## Choosing the voices separately

`guided_fourier_scales` is the selection step of guided Fourier mode on its own. It
returns the scale combinations `ndst(data, M, ...)` would analyse, strongest first, as
an N x M array that `ndst` accepts as `scales`:

```python
from ndst import guided_fourier_scales, ndst

scales, wavelengths = guided_fourier_scales(data, 1000, [13.5, 18, 3])
st = ndst(data, scales, [13.5, 18, 3], [0.25, 0.25, 0.25])       # as ndst(data, 1000, ...)
part = ndst(data, scales[:, :100], [13.5, 18, 3], [0.25, 0.25, 0.25],
            "full", "noboost")                                   # one batch of voices
```

Arguments: `data`, `nfreqs` (M; `None` for every candidate), `point_spacing`,
`min_wavelengths`, `max_wavelengths` (as the `ndst` options), `zero_mean` (`False`
matches `'nozeromean'`) and `zero_scales` (as `'zeroscales'`). Not available for 1-D. The scales are exactly those of guided
mode; the transform then agrees with guided mode to round-off, not bit for bit (guided
mode removes the mean twice). With `'full'`, each voice in `ST` does not depend on
which other voices are in the call, so batches can be joined. `C`, `A`, the `F` fields,
`HA`, `HR` and boosting do depend on the whole set of voices: use `'noboost'` and pick
the largest voice yourself when working in batches.

Edge case: for all-zero input, guided mode returns M zero-amplitude scales (MATLAB:
none), and `HA` is 0 rather than NaN. With boosting on (the default), `C`, `A`, `R` and
`BoostFactor` are NaN for all-zero input in every mode; use `'noboost'` to get zeros.

## Zero scales (`'zeroscales'`)

By default (as `nph_ndst.m`) every combination with a zero scale in any dimension is
dropped, so a wave whose wavevector lies along an axis (say zero meridional
wavenumber) is missed or forced onto the neighbouring bin, with the wrong direction
and too little amplitude. `'zeroscales', mask` keeps zero scales in the dimensions
where `mask` is true (typically the horizontal ones), except combinations that are
zero in all of them. Along such a dimension the window is a Gaussian on 0 as wide as
the window of scale 1, so the zero voice competes on equal terms with its neighbours
(on white noise it is not chosen more often than they are). Like them, it localises
a packet only coarsely across the axis: a packet along x that is narrow in y is
recovered at about 0.4 of its peak, as near-axis packets always were. A wider window
localises better but is chosen on noise (tested 2026-12-11). Scalar and N x M scales
only. Nyquist elements are never zero scales.
