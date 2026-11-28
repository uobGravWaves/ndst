"""N-dimensional Stockwell transform (S-transform).

``ndstockwell(data, scales, point_spacing, c, *options)`` returns a dict with the
dominant voice at each point, its frequencies and amplitudes, and (optionally) the
full transform; see ``help(ndstockwell.ndstockwell)``. A corrected Python version of
N. P. Hindley's MATLAB ``nph_ndst.m``; ``docs/validation.md`` lists the changes and
the checks against MATLAB.
"""

from ndstockwell._core import ndstockwell, nph_hilbertmask

__all__ = ["ndstockwell", "nph_hilbertmask"]
