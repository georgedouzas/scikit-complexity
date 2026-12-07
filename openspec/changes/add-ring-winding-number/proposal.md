## Why

Issue #127. `defects` locates the topological defects of an angle (phase) field on a two-dimensional lattice, but
there is no way to read the topological charge of a field on a one-dimensional ring: the winding number of the phase
along a closed path. It is the natural invariant of rotating waves and pulses in excitable or oscillatory media on a
ring, of twisted states of phase oscillators on a ring, and of a phase field along any closed contour drawn in a
two-dimensional field.

On scikit-complexity 0.9.0, and on the current code after `simplify-user-specs`, the snippet of the issue fails:

```python
import numpy as np
from skcomplex.core.analysis import defects

N = 64
alpha = -2 * np.pi * np.arange(N) / N   # one full turn of the phase around the ring
defects(alpha, period=2 * np.pi)
```

It raises `AnalysisError: defects reads a two-dimensional field, but got the shape (64,).` The current code
(`src/skcomplex/core/analysis/_defects.py`) has the signature `defects(source, *, period=np.pi, variables=None,
periodic=True)`, reads only arrays of two or three dimensions and the lattice states of a trajectory through
`_read_fields`, and sums wrapped differences only around plaquettes of a grid (`_windings`). It already has the
wrapping `_wrapped`, which maps a difference into `[-period/2, period/2)`, and reports charges in whole turns of
`2 pi`. Nothing reads a ring, a recorded run of a ring, or the states of a group of oscillators on a ring.

The issue expects a one-dimensional mode, such as `defects(field, period=2 * np.pi, kind='winding')`, or a separate
`winding(...)` analysis, that:

- takes an array of angles of shape `(N,)`, or `(frames, N)` for a recorded run, read as values on a closed ring (or
  along a closed path), together with the period of the angle;
- returns the winding `W = sum_i w(alpha[i+1] - alpha[i]) / period`, where `w` wraps each difference into
  `[-period/2, period/2)` and the sum closes the loop (`alpha[N] = alpha[0]`); for a run, one value per frame;
- returns `-1` for the snippet above, `0` for two opposite pulses (`+1` and `-1`), and `0` for a constant field.

Use cases of the issue:

- The winding of a rotating pulse in an excitable medium on a ring, which stays constant until two pulses of opposite
  charge annihilate.
- Twisted states `theta_k = 2 pi q k / N` of phase oscillators on a ring, and how the twist `q` changes when a state
  unwinds.
- The charge enclosed by a closed contour of a two-dimensional phase field, as an independent check of the charges
  that `defects` reports inside it.

## What Changes

- `defects` gains `kind`, a string option, with the settings of the kind in `kind_params`, as every analysis with
  kinds takes them: `'points'`, the present point defects of a two-dimensional field and the default, and
  `'winding'`, the winding number of a field along a closed ring.
- **BREAKING**: `periodic` becomes the setting of `'points'` in `kind_params`, `True` by default, since only that kind
  reads it and the analyses keep a keyword flat only when every kind reads it.
  `defects(field, periodic=False)` becomes `defects(field, kind_params={'periodic': False})`. `'winding'` takes no
  setting, since a ring is closed by definition, so `kind_params={'periodic': False}` with `kind='winding'` raises
  `AnalysisError` naming the setting, as an open path has no winding number. `period` and `variables` stay flat, since
  both kinds read the period and `variables` selects the data.
- With `kind='winding'`, an array of shape `(N,)` is one ring and one of shape `(frames, N)` one ring per frame. A
  trajectory gives its one-dimensional lattice state, or the group state that `variables` names, one member per site
  of the ring in member order.
- The winding of every frame is the sum of the wrapped differences around the closed ring, divided by a whole turn
  `2 pi`, the unit of the charges of `'points'`. For vectors (`period=2 * np.pi`) it is the integer `W` of the issue.
  For axes (`period=np.pi`) it is a multiple of `1/2`, so a contour around a `+1/2` nematic defect reads `1/2`, the
  charge `'points'` reports inside it.
- `DefectsResult` gains `windings`, the winding of every frame, an empty array for `'points'`. With `'winding'` the
  fields `positions` and `charges` are empty lists.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `trajectory-analysis`: `defects` reads the winding number of an angle field along a closed one-dimensional ring.

## Impact

- Code: `src/skcomplex/core/analysis/_defects.py` (`kind`, `kind_params` with `periodic`, the ring reader, the winding
  sum, `DefectsResult.windings`). Tests in `tests/core/analysis/test_defects.py`.
- No new dependencies.
- Docs: the docstrings of `defects` and `DefectsResult`, and the section Fields and lattices of
  `docs/overview/user_guide/analyse.md`.
- Breaking in signature only: calls that pass `periodic=` move it into `kind_params`, which in the repository are one
  test and the two doctests of `_defects.py`. `kind` defaults to `'points'`, whose results are unchanged.
