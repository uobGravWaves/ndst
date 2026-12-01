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

```bash
pip install git+https://github.com/uobGravWaves/ndst
```

Needs Python 3.11 or newer, numpy and scipy.

## Usage

```python
import numpy as np
from ndst import ndst

st = ndst(data)                                    # all defaults
st = ndst(data, scales, point_spacing, c)          # usual call
st = ndst(data, 1000, [13.5, 18, 3], [0.25, 0.25, 0.25])    # 3-D, guided mode
st = ndst(profile, np.arange(1, n_levels // 2 + 1), dz, 1,
          "minwavelengths", 4, "maxwavelengths", 30)       # 1-D profile
```

The output is a dict with the MATLAB field names (`st["A"]`, `st["F1"]`, `st["HA"]`
...). The arguments, options and outputs are described in `help(ndst)` and
in [docs/usage.md](docs/usage.md), which also gives the sign convention.

## What has been checked

- The faithful line-by-line port (in `tests/`) reproduces MATLAB `nph_ndst.m` on
  83,519 HIRDLS and SABER profiles and on AIRS granules, to single-precision
  round-off.
- `ndst` agrees with a MATLAB copy patched with the same corrections on
  28,515 comparisons (synthetic, limb and AIRS), and with an independent
  brute-force implementation in 2-D to 6-D.
- On 55,611 HIRDLS and SABER profiles detrended for gravity-wave analysis
  (Savitzky-Golay and Hindley23), `ndst` agrees with MATLAB except on 2
  profiles, where the MATLAB Hilbert mask is wrong (correction A1).
- Known answers: analytic signal, plane waves and wave packets up to 5-D.

Details, tolerances and the list of corrections (A1-G) are in
[docs/validation.md](docs/validation.md).

## Credit and citation

The transform was developed by Neil P. Hindley (University of Bath). Please cite:

- Hindley, N. P., Wright, C. J., Smith, N. D., Hoffmann, L., Holt, L. A.,
  Alexander, M. J., Moffat-Griffin, T. and Mitchell, N. J. (2019): Gravity waves in
  the winter stratosphere over the Southern Ocean: high-resolution satellite
  observations and 3-D spectral analysis, Atmos. Chem. Phys., 19, 15377-15414,
  https://doi.org/10.5194/acp-19-15377-2019

The 2-D and 3-D transforms were first described in:

- Hindley, N. P., Smith, N. D., Wright, C. J., Rees, D. A. S. and Mitchell, N. J.
  (2016): A two-dimensional Stockwell transform for gravity wave analysis of AIRS
  measurements, Atmos. Meas. Tech., 9, 2545-2565,
  https://doi.org/10.5194/amt-9-2545-2016
- Wright, C. J., Hindley, N. P., Hoffmann, L., Alexander, M. J. and Mitchell, N. J.
  (2017): Exploring gravity wave characteristics in 3-D using a novel S-transform
  technique: AIRS/Aqua measurements over the Southern Andes and Drake Passage,
  Atmos. Chem. Phys., 17, 8553-8575, https://doi.org/10.5194/acp-17-8553-2017

The S-transform itself:

- Stockwell, R. G., Mansinha, L. and Lowe, R. P. (1996): Localization of the complex
  spectrum: the S transform, IEEE Trans. Signal Process., 44, 998-1001,
  https://doi.org/10.1109/78.492555

Please also cite this software (see [CITATION.cff](CITATION.cff)).

Authors: Neil P. Hindley, Nathan D. Smith, D. Andrew S. Rees and Corwin J. Wright.
The Python version, its corrections and its tests were written with AI assistance
(Claude, Anthropic) and reviewed by C. J. Wright; N. P. Hindley agreed the
corrections A1, C1 and D1.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE).
