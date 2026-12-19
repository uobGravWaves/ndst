# ndst

N-dimensional Stockwell transform (S-transform) for wave analysis, in Python.

`ndst` finds, at every point of a 1-D to N-D array, the dominant local wave
(amplitude, wavenumbers in each dimension, phase) and an ST-filtered Hilbert
amplitude. It is a Python version of Neil Hindley's Matlab function
`nph_ndst.m`, used in our group for gravity-wave analysis of satellite, radar and model data.
It works for any number of dimensions (the MATLAB code handles 1-4).

Status: stable (1.0). Matches the MATLAB function on 1-D limb profiles and on AIRS
2-D and 3-D granules, apart from the documented corrections; see
[docs/validation.md](docs/validation.md).

## Install

GitHub only (not PyPI); Python 3.11 or newer, numpy and scipy. Install the
latest release (v1.1.0):

```bash
pip install "ndst @ git+https://github.com/uobGravWaves/ndst@v1.1.0"
```

## Usage

```python
import numpy as np
from ndst import ndst

# a 2-D plane wave: 8 cycles along the first axis (64 points), 4 along the second (48)
x, y = np.meshgrid(np.arange(64), np.arange(48), indexing="ij")
data = np.cos(2 * np.pi * (8 * x / 64 + 4 * y / 48))
st = ndst(data)                     # default scales, point spacing 1, c = 0.25
print(st["A"][32, 24], st["F1"][32, 24], st["F2"][32, 24])  # about 1, 0.125, 0.0833
```

The usual call is `ndst(data, scales, point_spacing, c, *options)`. The output is a
dict with the MATLAB field names (`st["A"]`, `st["F1"]`, `st["HA"]` ...). The
arguments, options, outputs, units and sign convention are described in `help(ndst)`
and in [docs/usage.md](docs/usage.md), which also has the calls used for AIRS and
limb data.

## What has been checked

- The faithful line-by-line port (in `tests/`) reproduces MATLAB `nph_ndst.m` on
  83,519 HIRDLS and SABER profiles to single-precision round-off, and on AIRS
  granules once both use the A1 Hilbert mask.
- `ndst` agrees with a MATLAB copy patched with the same corrections on
  28,515 comparisons (synthetic, limb and AIRS), and with an independent
  brute-force implementation in 2-D to 6-D.
- On 55,611 HIRDLS and SABER profiles detrended for gravity-wave analysis
  (Savitzky-Golay and Hindley23), `ndst` agrees with MATLAB except on 2
  profiles, where the MATLAB Hilbert mask is wrong (correction A1).
- Known answers: analytic signal, plane waves and wave packets up to 5-D.

Details, tolerances and the list of corrections (A1-G) are in
[docs/validation.md](docs/validation.md).

## Known limitations

- Guided Fourier mode (scalar `scales`) is not available for 1-D input.
- The default scales grow as 31^(N-1) x 15 combinations: use guided mode or explicit
  scales for N >= 3 ([docs/usage.md](docs/usage.md)).
- All-zero input: with boosting on (the default), `C`, `A`, `R` and `BoostFactor` are
  NaN; `HA` is 0.
- In guided mode `st["IN"]` has the mean removed (as MATLAB); otherwise it is the raw
  squeezed input.
- Deliberate differences from MATLAB `nph_ndst.m` (A1, C1, D1, E1, G) are listed in
  [docs/validation.md](docs/validation.md). The HA/HR outputs, amplitude boosting and
  guided Fourier mode come from `nph_ndst.m` itself and are not described in the
  papers below.
- The regression tests need reference outputs that are not in the repository; without
  them they skip, and only the known-answer tests run.

## Credit and citation

The transform was developed by Neil P. Hindley (University of Bath). Please cite:

- Hindley, N. P., Wright, C. J., Smith, N. D., Hoffmann, L., Holt, L. A.,
  Alexander, M. J., Moffat-Griffin, T. and Mitchell, N. J. (2019): Gravity waves in
  the winter stratosphere over the Southern Ocean: high-resolution satellite
  observations and 3-D spectral analysis, Atmos. Chem. Phys., 19, 15377-15414,
  [doi:10.5194/acp-19-15377-2019](https://doi.org/10.5194/acp-19-15377-2019)

The 2-D and 3-D transforms were first described in:

- Hindley, N. P., Smith, N. D., Wright, C. J., Rees, D. A. S. and Mitchell, N. J.
  (2016): A two-dimensional Stockwell transform for gravity wave analysis of AIRS
  measurements, Atmos. Meas. Tech., 9, 2545-2565,
  [doi:10.5194/amt-9-2545-2016](https://doi.org/10.5194/amt-9-2545-2016)
- Wright, C. J., Hindley, N. P., Hoffmann, L., Alexander, M. J. and Mitchell, N. J.
  (2017): Exploring gravity wave characteristics in 3-D using a novel S-transform
  technique: AIRS/Aqua measurements over the Southern Andes and Drake Passage,
  Atmos. Chem. Phys., 17, 8553-8575, [doi:10.5194/acp-17-8553-2017](https://doi.org/10.5194/acp-17-8553-2017)

The S-transform itself:

- Stockwell, R. G., Mansinha, L. and Lowe, R. P. (1996): Localization of the complex
  spectrum: the S transform, IEEE Trans. Signal Process., 44, 998-1001,
  [doi:10.1109/78.492555](https://doi.org/10.1109/78.492555)

Please also cite this software: [doi:10.5281/zenodo.25413700](https://doi.org/10.5281/zenodo.25413700)
(all versions; see [CITATION.cff](CITATION.cff)).

Authors: Neil P. Hindley, Nathan D. Smith, D. Andrew S. Rees and Corwin J. Wright.
The Python version, its corrections and its tests were written with AI assistance
(Claude, Anthropic) and reviewed by C. J. Wright; N. P. Hindley agreed the
corrections A1, C1 and D1.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE).
