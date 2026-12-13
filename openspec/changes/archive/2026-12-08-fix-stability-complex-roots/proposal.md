## Why

Closes #122. Without `points`, `stability(CuspFormSystem(beta1=0.5))` returns 3 classifications, but the system has
one real fixed point: the two complex roots come back as `'unstable focus'`. With `μ2 = -1` and `μ1 = 0` (`beta2=-1`,
`beta1=0`), the complex roots come back as `'unstable node'`. Expected: only real fixed points, so roots whose imaginary
part is non-zero are dropped. The issue relates this to #111, the missing Adler branch: fixed-point enumeration should
be both complete and real.

**State on the current code (2026-12-07, after `simplify-user-specs`): it still reproduces.**

- `stability(CuspFormSystem(beta1=0.5))` (default `beta2 = 1`) returns the three Cardano roots of
  `β1 + β2 x - x³ = 0` with the parameters as symbols, two of them with the factor `(±I sqrt(3) + 1)`. Their
  eigenvalues are `-3.2589`, `0.1295 - 0.9094i`, and `0.1295 + 0.9094i`, classified
  `['stable node', 'unstable focus', 'unstable focus']`.
- `stability(CuspFormSystem(beta1=0.0, beta2=-1.0))` returns the roots `0` and `±i`, with the eigenvalues `-1`, `2`,
  `2` of `β2 - 3x²`, classified `['stable node', 'unstable node', 'unstable node']`.
- With the values substituted before solving, `kind_params={'parameters': {'cusp_form.beta1': 0.5}}`, Sage returns the
  real root alone, classified `['stable node']`. The bug is in the symbolic path that keeps the parameters as symbols,
  which is the default.
- Inside the cusp, `beta1=0.1, beta2=1.0`, the three real roots also come as Cardano expressions that contain `I`
  (the irreducible case), and their eigenvalues carry imaginary parts of about `1e-15`. A filter on the text of the
  expression would wrongly drop them.

## What Changes

- The fixed points that `stability` finds, symbolically or numerically, are real: a root whose value at the parameter
  values has an imaginary part above a relative tolerance is dropped, and a real root written with complex numbers,
  as in the irreducible case of the cubic, is kept.
- Points that a user gives through `points` are analysed as given, unfiltered.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `symbolic-analysis`: adds a requirement that the fixed points found are real.

## Impact

- Code: `_find_points` in `src/skcomplex/core/analysis/_stability.py`.
- Tests: `tests/core/analysis/test_stability.py`.
- Related: `fix-stability-periodic-branches` (#111) makes the enumeration complete for periodic states.
- Not breaking for correct uses. Results lose the complex roots that were reported as fixed points.
