# ndstockwell

N-dimensional Stockwell transform (S-transform) for wave analysis, in Python.

`ndstockwell` finds, at every point of a 1-D to N-D array, the dominant local wave
(amplitude, wavenumbers in each dimension, phase) and an ST-filtered Hilbert
amplitude. It is a corrected Python version of N. P. Hindley's MATLAB function
`nph_ndst.m`, used for gravity-wave analysis of satellite, radar and model data.
It works for any number of dimensions (the MATLAB code handles 1-4).

Status: alpha (0.x). Matches the MATLAB function on 1-D limb profiles and on AIRS
2-D and 3-D granules, apart from the documented corrections; see
[docs/validation.md](docs/validation.md).

## Install

```bash
pip install git+https://github.com/uobGravWaves/ndstockwell
```

Needs Python 3.11 or newer, numpy and scipy.

## Usage

```python
import numpy as np
from ndstockwell import ndstockwell

st = ndstockwell(data)                                    # all defaults
st = ndstockwell(data, scales, point_spacing, c)          # usual call
st = ndstockwell(data, 1000, [13.5, 18, 3], [0.25, 0.25, 0.25])    # 3-D, guided mode
st = ndstockwell(profile, np.arange(1, n_levels // 2 + 1), dz, 1,
                 "minwavelengths", 4, "maxwavelengths", 30)       # 1-D profile
```

The output is a dict with the MATLAB field names (`st["A"]`, `st["F1"]`, `st["HA"]`
...). The arguments, options and outputs are described in `help(ndstockwell)` and
in [docs/usage.md](docs/usage.md), which also gives the sign convention.

## What has been checked

- The faithful line-by-line port (in `tests/`) reproduces MATLAB `nph_ndst.m` on
  83,519 HIRDLS and SABER profiles and on AIRS granules, to single-precision
  round-off.
- `ndstockwell` agrees with a MATLAB copy patched with the same corrections on
  28,515 comparisons (synthetic, limb and AIRS), and with an independent
  brute-force implementation in 2-D to 6-D.
- On 55,611 HIRDLS and SABER profiles detrended for gravity-wave analysis
  (Savitzky-Golay and Hindley23), `ndstockwell` agrees with MATLAB except on 2
  profiles, where the MATLAB Hilbert mask is wrong (correction A1).
- Known answers: analytic signal, plane waves and wave packets up to 5-D.

Details, tolerances and the list of corrections (A1-G) are in
[docs/validation.md](docs/validation.md).

## Credit and citation

> DRAFT – credit to be agreed with N. P. Hindley.

The transform was developed by Neil P. Hindley (University of Bath). Please cite the
papers describing it:

- Hindley, N. P., Smith, N. D., Wright, C. J., Rees, D. A. S. and Mitchell, N. J.
  (2016): A two-dimensional Stockwell transform for gravity wave analysis of AIRS
  measurements, Atmos. Meas. Tech., 9, 2545-2565,
  https://doi.org/10.5194/amt-9-2545-2016
- Wright, C. J., Hindley, N. P., Hoffmann, L., Alexander, M. J. and Mitchell, N. J.
  (2017): Exploring gravity wave characteristics in 3-D using a novel S-transform
  technique: AIRS/Aqua measurements over the Southern Andes and Drake Passage,
  Atmos. Chem. Phys., 17, 8553-8575, https://doi.org/10.5194/acp-17-8553-2017

and this software (see [CITATION.cff](CITATION.cff)).

Authors: Neil P. Hindley (method and MATLAB implementation) and Corwin J. Wright
(Python version). Nathan D. Smith gave significant help implementing the 3-D
transform mathematically (Wright et al., 2017). The Python port, its corrections and
its tests were written with AI assistance (Claude, Anthropic) and reviewed by
C. J. Wright; N. P. Hindley agreed the corrections A1, C1 and D1.

## Licence

BSD 3-Clause; see [LICENSE](LICENSE).
