"""Save ndstockwell outputs on the MATLAB reference inputs, for test_nph_ndst_regression.py.

Reads the inputs and call arguments of every case in
    <LocalDataDir>/corwin/tests/nph_ndst_reference.mat      (made by make_nph_ndst_reference.m)
runs ndstockwell on each, and saves every output field to
    <LocalDataDir>/corwin/tests/nph_ndst_v2_reference.npz   (old name kept)
Keys are '<case name>/<field>' ('<case name>/<field>/<i>' for cell-format fields, and
'<case name>/_error' if the call failed), plus '_info' (date, machine, numpy/scipy versions).
No pickling, so it loads with np.load(..., allow_pickle=False).

Run after an intended change to ndstockwell, once the differences reported by the regression
test have been checked:
    ~/.venvs/gw-analysis/bin/python <this folder>/make_ndstockwell_reference.py
It refuses to overwrite an existing reference file: rename or delete the old one first.
Set NDST_REF_DIR to read and write somewhere else.

Corwin Wright, c.wright@bath.ac.uk, and Claude, 2026/11/24

change log:
  2026/11/24 [Claude] created
  2026/11/28 [Claude] nph_ndst_v2 renamed ndstockwell; reference file name unchanged
"""
import os
import platform
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_nph_ndst_regression as T   # noqa: E402  (reads the MATLAB reference, rebuilds the calls)

if not T.Cases:
    sys.exit('MATLAB reference %s not found: run make_nph_ndst_reference.m first' % T.MatlabRef)
if T.V2Ref.exists():
    sys.exit('%s exists: rename or delete it first' % T.V2Ref)

Out = {}
for Name, IN, Args, _, _ in T.Cases:
    ST, Err = T.run(T.ndstockwell, IN, Args)
    if Err:
        Out[Name + '/_error'] = np.array(Err)
        continue
    for k, v in T.flatten(ST).items():
        Out[Name + '/' + k] = v
Out['_info'] = np.array('made %s on %s; python %s, numpy %s, scipy %s; inputs from %s' % (
    time.strftime('%Y-%m-%d %H:%M'), platform.node(), platform.python_version(), np.__version__,
    scipy.__version__, T.MatlabRef))
np.savez_compressed(T.V2Ref, **Out)
print('%d cases saved to %s (%.1f MB)' % (len(T.Cases), T.V2Ref, os.path.getsize(T.V2Ref) / 1e6))
