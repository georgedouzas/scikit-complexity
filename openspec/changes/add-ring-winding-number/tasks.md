## 1. Winding kind

- [x] 1.1 Add `kind` and `kind_params` to `defects` in `src/skcomplex/core/analysis/_defects.py`, with a module-level
  `KINDS = {'points': {'periodic': True}, 'winding': {}}` read by `_get_kind_params`, remove the flat `periodic`, move
  the test of `tests/core/analysis/test_defects.py` and the two doctests that pass `periodic=False` to
  `kind_params={'periodic': False}`, and verify the existing tests pass with the same values and the Periodic setting
  of the points kind scenario
- [x] 1.2 Add the private `_ring_windings(frames, period)` that wraps the differences of neighbouring angles with
  `_wrapped`, closes the loop, and divides by `2 pi`, and verify with tests the scenarios One full turn (the snippet of
  #127 gives `-1`), Opposite pulses, Constant field, Twisted states of a recorded run, and Axes without head and tail
- [x] 1.3 Raise `AnalysisError` for arrays of three or more dimensions, rings of fewer than two angles, and
  non-positive periods under `kind='winding'`, and verify the Three-dimensional array scenario with a test
- [x] 1.4 Read a group state named by `variables` through `get_values` for `kind='winding'` on a trajectory, and verify
  with a test on a short run of phase oscillators on a ring started in a twisted state of `q = 2`
- [x] 1.5 Add the field `windings` to `DefectsResult` with a default empty array and its docstring, fill it for
  `kind='winding'`, and verify the Points kind unchanged scenario with a test
- [x] 1.6 Add a test that the winding along the border of a square of a two-dimensional field with a `+1` and a `-1`
  vortex equals the sum of the charges `defects` gives inside it, `1` for one vortex and `0` for both
- [x] 1.7 Update the docstrings of `defects` (the kinds, the two readings of a two-dimensional array, the unit of the
  winding) with a doctest of the snippet of #127 returning `[-1.0]`, and verify the doctest runs

## 2. Documentation

- [x] 2.1 Add the winding of a ring to the section Fields and lattices of `docs/overview/user_guide/analyse.md`, with a
  runnable block on a twisted state, and verify it passes under `pytest-markdown-docs`
- [ ] 2.2 Commit the change as a conventional `feat` commit that references #127, with a `BREAKING CHANGE` footer that
  names `periodic` moved into `kind_params`, and verify `nox -s changelog` lists it

## 3. Verification

- [ ] 3.1 Run `nox -s checks`, `pytest tests/core/analysis/test_defects.py`, and the strict docs build, and fix every
  finding
