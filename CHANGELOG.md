# Changelog

All notable changes to this package. Versions follow semantic versioning.

## [Unreleased]
- New option `'zeroscales', mask` (and `guided_fourier_scales(..., zero_scales=)`):
  zero scales allowed in the masked dimensions, so waves along an axis are found;
  window on 0 sized from the combination's total wavenumber over the mask. Off by
  default: outputs unchanged. Version 1.1.0 (not tagged). [Claude]
- Docs: install from the v1.0.0 tag; `st["IN"]` in guided
  mode and NaN outputs for all-zero input documented; known limitations listed in the
  README. No code changes. [Claude]

## [1.0.0] - 2026-12-01
First release. The interface (`ndst`, `guided_fourier_scales`, `nph_hilbertmask`, the
output keys) is now stable under semantic versioning.
- First packaged version (0.1.0). Corrected Python version of MATLAB `nph_ndst.m`
  (file dated 2023/04/22): index-based Hilbert mask (A1), 1-D `ST` not conjugated
  (C1), 1-D boosting on by default as in the MATLAB code (D1), optional arguments
  (E1), any number of dimensions (G); see `docs/validation.md`. [Claude]
- Renamed from `nph_ndst_v2`; the first argument is called `data` (was `IN`); output
  keys unchanged. Outputs bit-identical to the 2026-11-24 version. [Claude]
- Package and function named `ndst`; authors, citation (Hindley et al., 2019) and
  licence agreed with N. P. Hindley. [Claude]
- New `guided_fourier_scales`: guided Fourier mode's choice of scales as a function of
  its own, for passing to `ndst` as explicit scales (e.g. in batches). `ndst` outputs
  unchanged. [Claude]
