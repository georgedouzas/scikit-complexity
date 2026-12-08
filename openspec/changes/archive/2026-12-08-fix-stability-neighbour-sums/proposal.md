## Why

Closes #134. The issue reports that `stability()` refuses network systems whose dynamics sum over neighbours, such as
`TippingCascadeNetworkSystem`, so their fixed points cannot be classified and their Jacobian cannot be read, although
the vector field is an explicit polynomial. On scikit-complexity 0.9.0:

```python
from skcomplex.core.analysis import stability
from skcomplex.systems.physics.climate import TippingCascadeNetworkSystem

system = TippingCascadeNetworkSystem(None, c=[1.2, 0, 0, 0], d=0.17)
stability(system, points=[{"elements.x": [1.199, -0.633, -0.967, -0.997]}])
```

- Actual on 0.9.0: `AnalysisError: The system has callable laws or sums over group members into single elements,
  which have no symbolic vector field. Write the sums as reductions, or analyse one ...`
- Expected: the Jacobian at the given point, `J = diag(1 - 3 x_i^2) + d A` with `A` the adjacency matrix of the graph,
  its eigenvalues, and the classification. At the point above `J` is symmetric and its largest eigenvalue is about
  `-0.174`, a stable node close to a fold. Without `points`, as for other systems, the fixed points where they can be
  found.
- The issue suggests that, where a symbolic Jacobian is not available, a numerical one, from finite differences of the
  compiled right-hand side at the given points, would already cover most uses.
- Use cases: locating the fold at which a cascade of coupled tipping elements starts, from the eigenvalue that crosses
  zero as the forcing changes; linear stability of equilibria of other network systems with neighbour sums (consensus,
  coupled oscillators, epidemic models on graphs); checking the early-warning indicators of a network against the
  eigenvalue of the slowest mode.

**State on the current code (2026-12-07, after `simplify-user-specs`).** The system now takes keyword arguments only
(`graph=None`) and the points are `kind_params={'points': [...]}`. The `AnalysisError` is gone, but the result is now
silently wrong:

- The point as the issue writes it, `{'elements.x': [...]}`, raises `KeyError: 'elements.x[0]'`, since a point needs
  one key per component, `elements.x[0]` to `elements.x[3]`.
- With those keys the Jacobian is `diag(1 - 3 x_i^2)` alone, without `d A`. Its eigenvalues are
  `[-3.3128, -0.2021, -1.8053, -1.9820]`, where `diag(1 - 3 x_i^2) + d A` of the path graph has
  `[-3.3221, -2.0894, -1.7156, -0.1750]`. The leading eigenvalue is off by 0.027, so the distance to the fold is wrong.
- Every node's equation reads the same unexpanded placeholder `_neighbours_0` of the neighbour sum, which the Jacobian
  treats as a constant, and the same control `0.3849 c_coupling` with `c_coupling = 1.2`, the first node's value (the
  per-member parameter collapse of #131, fixed by `fix-stability-member-parameters`).
- Without `points`, `stability(system)` raises `TypeError: unable to simplify to float approximation`, from the
  placeholder that stays in the numeric root search.

## What Changes

- `stability` writes every neighbour reduction over a fixed graph out as an explicit expression of each member's
  neighbours, so the Jacobian, the fixed points, and the eigenvalues include the coupling, such as `d A` of the tipping
  cascade.
- A neighbour reduction that has no explicit symbolic form, a maximum, minimum, argmax, component, shortest-path, or
  hyperedge reduction, or one over neighbours that move, raises `AnalysisError` that names the reduction. An
  unexpanded placeholder never reaches the Jacobian, so no wrong result is returned without an error.
- A point may give a group state by its name with one value per member, `{'elements.x': [...]}`, besides one key per
  component.
- Without `points`, the fixed points of such systems are solved or searched as for other systems, with no `TypeError`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `symbolic-analysis`: adds requirements for neighbour sums in the fixed-point analysis and for group states in the
  given points.

## Impact

- Code: `src/skcomplex/core/analysis/_groups.py` (`_Expansion` expands `problem.neighbourhoods`) and
  `src/skcomplex/core/analysis/_stability.py` (points of group states, the leftover-placeholder check).
- Depends on `fix-stability-member-parameters` for the per-node control `c`.
- Tests: `tests/core/analysis/test_stability.py`.
- Not breaking. Systems whose results were wrong now get the right ones or an `AnalysisError`.
