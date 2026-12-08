## Context

`defects` in `src/skcomplex/core/analysis/_defects.py` reads a two-dimensional field (or frames of one) through
`_read_fields`, which returns an array as it is or the lattice state of a trajectory. `_wrapped` wraps angle
differences into `[-period/2, period/2)`, and `_windings` sums the wrapped differences around every plaquette, walked
right along axis 1, down along axis 0, left, and up, and divides by `2 pi`. The function has no `kind`, while the other
analyses take `kind` and `kind_params` with the defaults of every kind in a module-level `KINDS` read by
`_get_kind_params`, as `alignment` does. See proposal.md for the motivation and for what the current code offers.

## Goals / Non-Goals

**Goals:**
- One closed-loop winding per frame for a ring of angles, with the wrapping and the unit of `kind='points'`.
- The examples of issue #127 as tests: `-1` for one turn, `0` for opposite pulses, `0` for a constant field.

**Non-Goals:**
- Extracting a contour from a two-dimensional field. The user passes the angles along the contour in order; the
  contour check is a test, not an option.
- Open chains. The ring is always closed (`alpha[N] = alpha[0]`).
- Locating the pulses or the phase slips along the ring.

## Decisions

- **A kind of `defects`, not a new analysis `winding`.** The issue allows either. The winding of a ring and the
  charges of plaquettes are the same topological charge measured on different supports, and the constitution makes
  one quantity family one function with a `kind` and `kind_params`. `kind='points'` (the default) is the current
  behaviour; `kind='winding'` is new.
- **`periodic` moves into `kind_params` of `'points'`, a breaking change.** Under the rule of the analyses set by
  `simplify-user-specs`, a keyword stays flat only when every kind reads it, when it selects the data, or when it is
  `random_state`, and everything else goes in `kind_params`. `period` is read by both kinds and stays flat, and
  `variables` selects the data and stays flat. `periodic` is read only by `'points'`, since a ring is closed by
  definition, so `KINDS = {'points': {'periodic': True}, 'winding': {}}`, read by `_get_kind_params`, which refuses
  `periodic` under `'winding'` with an `AnalysisError` naming the setting. Keeping `periodic` flat and ignoring it, or
  raising for `periodic=False` only, under `'winding'` was rejected: a flat keyword that one kind does not read breaks
  the rule, and the callers that pass it are one test and two doctests.
- **Decided (user, 2026-12-07): divide by `2 pi`, not by `period`, as the charges of `defects` are.** The issue
  writes `W = sum w(...) / period`, which equals the chosen rule for `period = 2 pi`, the case of every example in
  the issue. For `period = np.pi` dividing by `2 pi` gives half-integer
  windings of axis fields, the unit `_windings` already uses for `+-1/2` charges, so the contour check of the third use
  case holds for nematic fields too. Alternative rejected: dividing by `period`, which would give a nematic ring a
  winding twice the charge `defects` reports for the same field.
- **Shape rules.** For `kind='winding'` an array of one dimension is one frame, and of two dimensions one frame per
  row, so `(frames, N)` matches the recorded runs of the issue. Shapes of three or more dimensions, rings of fewer
  than two angles, and non-positive periods raise `AnalysisError` naming the shape or the period.
- **Trajectories.** `_read_fields` returns the lattice state of a trajectory, so a one-dimensional lattice works as it
  is. For a group of phase oscillators on a ring, `variables` naming a group state reads `trajectory.get_values(name)`,
  one row per frame in member order; a group whose members change raises `AnalysisError`.
- **Result.** `DefectsResult` gains `windings: Array`, one value per frame, rounded to 6 decimals like `charges`, and
  empty (`np.empty(0)`) for `kind='points'`, given as a dataclass default so current constructions keep working. For
  `kind='winding'`, `positions` and `charges` are empty lists. Values stay floats so that half-integer windings of
  axis fields are exact; the docstring states they are whole numbers for `period = 2 pi`.

## Risks / Trade-offs

- [Undersampled rings, where neighbouring angles differ by about half a turn, give a winding that depends on
  rounding] → The docstring states the sampling condition; a difference of exactly half a turn wraps to `-period/2`,
  as `_wrapped` does today.
- [A two-dimensional array means a lattice for `kind='points'` and frames of a ring for `kind='winding'`] → The kind
  is explicit and the docstring of `source` states both readings.

## Migration Plan

`defects(field, periodic=False)` becomes `defects(field, kind_params={'periodic': False})`. The commit carries a
`BREAKING CHANGE` footer that says so.
