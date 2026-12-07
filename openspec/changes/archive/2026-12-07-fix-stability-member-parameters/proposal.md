## Why

Closes #131. The issue reports that `stability()` gives the wrong Jacobian, and so the wrong eigenvalues and
classification, for `GeneralizedLotkaVolterraSystem`: the interaction term is treated as a constant and is not
differentiated. On scikit-complexity 0.9.0 the reproduction was:

```python
from skcomplex.core.analysis import stability
from skcomplex.systems.biology.ecology import GeneralizedLotkaVolterraSystem

# dx/dt = x (b + a x) with b = 1, a = -0.5: fixed point x* = 2, eigenvalue b + 2 a x* = -1
system = GeneralizedLotkaVolterraSystem([0.5], b=[1.0], a=[[-0.5]])
result = stability(system, points=[{"species.x[0]": 2.0}])
print(result.jacobian, result.eigenvalues, result.classifications)
print(stability(system).fixed_points)
```

- Actual on 0.9.0: `jacobian == [b_species__0]`, `eigenvalues == [array([1.+0.j])]`,
  `classifications == ['unstable node']`. The equation was reported as `b_species*x_species + _neighbours_0`, and
  `_neighbours_0`, the term `a x^2` of the interaction, did not enter the Jacobian. Without `points`, the fixed point
  came back unresolved, as the symbol `-_neighbours_0/b_species__0`.
- Expected: the Jacobian `b + 2 a x` at the fixed point, `-1`, classified as a stable node, and without `points` the
  fixed points `0` and `-b/a = 2`. With several species the Jacobian at an interior fixed point is
  `diag(b + A x) + diag(x) A`.
- Why it matters: the logistic equation and the competitive and predator-prey Lotka-Volterra systems are the standard
  first examples of linear stability analysis. With the bug, `stability()` reported every interior equilibrium of
  these systems through the growth rates alone, so stable coexistence points were classified as unstable.

**State on the current code (2026-12-07, after `simplify-user-specs`).** The snippet no longer runs as written: the
system takes keyword arguments only (`x=[0.5]`), and the points are a setting of the kind,
`kind_params={'points': [...]}`. Written that way, the reported part is fixed. The interaction is now expanded:
`jacobian == [b_growth - 1.0*x_species__0]`, `eigenvalues == [array([-1.+0.j])]`, `['stable node']`, and the fixed
points are `0` and `2*b_growth`. With two species, `b=[1, 1]` and `a=[[-1, -0.5], [-0.5, -1]]`, the Jacobian has the
off-diagonal `-0.5 x_i` and the interior point `2/3 b` is a stable node.

The issue's multi-species case still fails, for another reason: a parameter with one value per member that is declared
on an interaction, such as the growth rates `growth.b`, collapses into one symbol that takes the first member's value.
With `b=[1.0, 2.0]` and `a=[[-1, 0], [0, -1]]`:

- `stability(system).fixed_points` is `(0, 0), (0, b_growth), (b_growth, 0), (b_growth, b_growth)` with
  `b_growth = 1.0`, where the fixed points are `(0, 0), (0, 2), (1, 0), (1, 2)`;
- at the point `(1, 2)` the eigenvalues are `[-1, -3]`, where `diag(b + A x) + diag(x) A` gives `[-1, -2]`;
- the parameter values the analysis uses are `{b_growth: 1.0, a_glv: -1.0}`.

The same collapse gives every node of `TippingCascadeNetworkSystem` the control `c = 1.2` of the first node (#134).

## What Changes

- `stability` gives every member of a group its own value of a per-member parameter of an interaction bound to the
  group, in the equations, the Jacobian, the fixed points, and the eigenvalues, as it already does for parameters
  declared on the group's element.
- Regression tests pin the issue's single-species case and the heterogeneous multi-species case against the closed
  forms `b + 2 a x` and `diag(b + A x) + diag(x) A`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `symbolic-analysis`: adds a requirement that the fixed-point analysis keeps per-member parameter values of
  interactions.

## Impact

- Code: `_Dynamics._expand_groups` in `src/skcomplex/core/analysis/_stability.py` and `_Expansion` in
  `src/skcomplex/core/analysis/_groups.py`. `invariants` and other users of `_Expansion` gain the same fix.
- Tests: `tests/core/analysis/test_stability.py`.
- Not breaking. Results change only for systems whose per-member interaction parameters differ across members, where
  the old results were wrong.
