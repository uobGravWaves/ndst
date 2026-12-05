# Contributing to ndst

## Layout
- The package is `src/ndst/`; the transform is in `_core.py` and is exported
  from `__init__.py`.
- `tests/` holds the tests, the faithful port of MATLAB `nph_ndst.m`
  (`tests/nph_ndst.py`, test-only) and the scripts that make the reference outputs
  (`tests/matlab/` for MATLAB).

## Style
- PEP 8 naming throughout, including inside functions (`snake_case` variables and
  functions, `UPPER_CASE` constants). `ruff check .` enforces this (rule set `N`).
  The one exception is the faithful port `tests/nph_ndst.py`, which keeps MATLAB's
  names so it can be compared with `nph_ndst.m` line by line.
- Output keys keep the MATLAB field names (`A`, `F1`, `HA`, ...), so results can be
  compared with MATLAB.
- Keep dependencies few (numpy and scipy). Change them with `uv add` / `uv remove`
  and commit `pyproject.toml` and `uv.lock` together.

## Changing behaviour
- Any change to the outputs needs before/after tests and a one-line entry in
  `CHANGELOG.md`. Keep the MATLAB order of operations so
  the code can still be compared with `nph_ndst.m`.
- After an intended change, check the differences reported by
  `tests/test_nph_ndst_regression.py`, then remake the reference with
  `tests/make_ndst_reference.py` (it will not overwrite the old file: rename or
  delete it first).
- Common MATLAB porting traps: MATLAB is column-major (`order="F"`); MATLAB `'` is
  a conjugating transpose; `sort` is stable in MATLAB (`kind="stable"`); float32
  can flip `argmax` ties; never test floats for exact equality unless the test is
  meant to be bit-for-bit.

## Science
- Equations and citations are checked against the source; anything not yet
  checked is marked UNVERIFIED.

## Tests
- `uv sync --extra dev`, then `uv run ruff check .` and `uv run pytest`.
  `pip install -e ".[dev]"` also works, with the newest allowed versions.
  CI runs the locked versions on Python 3.12 (Linux and Windows), on pull requests
  and by hand.
- The regression tests need the reference outputs, which are not in the repository:
  set `NDST_REF_DIR` to the folder holding them. Without it they skip; a skip is
  not a pass. State the tolerance in every numerical comparison.

## Git
- Work on a branch and open a pull request; don't push to `main`.
- Don't commit data, reference outputs or environments.
- Semantic versioning. Note user-visible changes in `CHANGELOG.md` under
  "Unreleased".
