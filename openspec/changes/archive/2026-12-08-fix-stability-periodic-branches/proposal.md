## Why

Closes #111. `stability(AdlerEquationSystem(0.0, detuning=0.5, epsilon=1.0))` returns
`fixed_points=[{'difference.phi': -arcsin(detuning/epsilon)}]`, classified as an unstable node. The second branch,
`φ = π + arcsin(Δω/ε) = 7π/6`, the stable node, is missing. Expected: all fixed points in one period of the angle, each
with its classification. #122 asks for the other half of the same property: the enumeration of fixed points should be
both complete and real.

**State on the current code (2026-12-07, after `simplify-user-specs`): it still reproduces.** The system now takes
keyword arguments only, so the call is `AdlerEquationSystem(phi=0.0, detuning=0.5, epsilon=1.0)`.

- `stability(...)` returns `[{'difference.phi': -arcsin(detuning_locking/epsilon_locking)}]`, classified
  `['unstable node']`.
- With the values substituted before solving, `kind_params={'parameters': {'locking.detuning': 0.5}}`, it returns
  `[{'difference.phi': -1/6*pi}]`, `['unstable node']`, still one branch.
- Sage `solve` returns the principal branch of `arcsin` only, also with `to_poly_solve=True`. With
  `to_poly_solve='force'` and numbers, it returns both families `-π/6 + 2π z` and `-5π/6 + 2π z`, but with the
  parameters as symbols it returns nothing.
- The phase difference is declared without a period (`Element('difference', values={'phi': ...})`), so the analysis
  has no declared sign that `phi` is an angle, though the rate `Δω + ε sin φ` is `2π`-periodic in it.

## What Changes

- For a state in which every rate is periodic, declared through the state's `period` or found by the rates being
  unchanged under a shift of `2π`, `stability` completes the roots of `solve` with their other branches in one period,
  so the Adler equation gets both `-arcsin(Δω/ε)` and `π + arcsin(Δω/ε)`, each classified.
- Points that differ by a whole period are reported once.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `symbolic-analysis`: adds a requirement that the fixed points of periodic states cover one period.

## Impact

- Code: `_find_points` in `src/skcomplex/core/analysis/_stability.py`, which reads the `period` of state entries.
- Tests: `tests/core/analysis/test_stability.py`.
- Related: `fix-stability-complex-roots` (#122) filters the roots to the real ones, and runs first on the same points.
- Not breaking. Results gain the missing branches of periodic systems.
