"""N-dimensional Stockwell transform (S-transform; Stockwell et al. 1996,
https://doi.org/10.1109/78.492555).

``ndst(data, scales, point_spacing, c, *options)`` returns a dict with the
dominant voice at each point, its frequencies and amplitudes, and (optionally) the
full transform; see ``help(ndst.ndst)``. A corrected Python version of
N. P. Hindley's MATLAB ``nph_ndst.m``; ``docs/validation.md`` lists the changes and
the checks against MATLAB.
"""

from ndst._core import guided_fourier_scales, ndst, nph_hilbertmask

__all__ = ["guided_fourier_scales", "ndst", "nph_hilbertmask"]
