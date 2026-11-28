"""Save ndstockwell outputs on the MATLAB reference inputs, for
test_nph_ndst_regression.py.

Reads the inputs and call arguments of every case in
    <NDST_REF_DIR>/nph_ndst_reference.mat      (made by matlab/make_nph_ndst_reference.m)
runs ndstockwell on each, and saves every output field to
    <NDST_REF_DIR>/ndstockwell_reference.npz
Keys are '<case name>/<field>' ('<case name>/<field>/<i>' for cell-format fields, and
'<case name>/_error' if the call failed), plus '_info' (date, machine, numpy/scipy
versions). No pickling, so it loads with np.load(..., allow_pickle=False).

Run after an intended change to ndstockwell, once the differences reported by the
regression test have been checked:
    NDST_REF_DIR=<folder> python tests/make_ndstockwell_reference.py
It refuses to overwrite an existing reference file: rename or delete the old one first.

Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/11/24

change log:
  2026/11/24 [Claude] created
  2026/11/28 [Claude] nph_ndst_v2 renamed ndstockwell; reference file name unchanged
  2026/11/28 [Claude] PEP 8 names; NDST_REF_DIR required; ndstockwell_reference.npz
"""

import os
import platform
import sys
import time

import numpy as np
import scipy

_HERE = os.path.dirname(os.path.abspath(__file__))
# the faithful port and the test module (tests/) and the package (src/), uninstalled
sys.path[:0] = [_HERE, os.path.join(os.path.dirname(_HERE), "src")]
import test_nph_ndst_regression as t  # noqa: E402  (reads the MATLAB reference)

if t.REF_DIR is None:
    sys.exit("set NDST_REF_DIR to the folder holding nph_ndst_reference.mat")
if not t.CASES:
    sys.exit(
        "MATLAB reference %s not found: run make_nph_ndst_reference.m first"
        % t.MATLAB_REF
    )
if t.NDST_REF.exists():
    sys.exit("%s exists: rename or delete it first" % t.NDST_REF)

out = {}
for name, data, args, _, _ in t.CASES:
    st, err = t.run(t.ndstockwell, data, args)
    if err:
        out[name + "/_error"] = np.array(err)
        continue
    for k, v in t.flatten(st).items():
        out[name + "/" + k] = v
out["_info"] = np.array(
    "made %s on %s; python %s, numpy %s, scipy %s; inputs from %s"
    % (
        time.strftime("%Y-%m-%d %H:%M"),
        platform.node(),
        platform.python_version(),
        np.__version__,
        scipy.__version__,
        t.MATLAB_REF,
    )
)
np.savez_compressed(t.NDST_REF, **out)
size_mb = os.path.getsize(t.NDST_REF) / 1e6
print("%d cases saved to %s (%.1f MB)" % (len(t.CASES), t.NDST_REF, size_mb))
