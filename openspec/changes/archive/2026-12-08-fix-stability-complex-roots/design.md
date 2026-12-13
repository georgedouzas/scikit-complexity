## Context

`_find_points` of `src/skcomplex/core/analysis/_stability.py` solves the fixed-point equations with Sage `solve`,
with the parameters as symbols unless `parameters` substitutes them. `_declare_domains` declares the states real, but
Sage still returns every root of a polynomial, and `_is_point` keeps every solution that fixes every state. For the
cubic, Cardano's formula writes all three roots with `I`, real or not, so whether a root is real depends on the
parameter values, not on the text of the expression. `_numeric_points` already searches the reals only.

## Goals / Non-Goals

**Goals:**
- Only real fixed points among those found, decided at the parameter values.
- Keep the symbolic expressions of the real roots.

**Non-Goals:**
- Rewriting a real root given in complex radicals into a real form, such as the trigonometric form of the cubic.
- Fixed points of complex states. Their entries are split into real and imaginary components, so they are real
  states for the analysis already.

## Decisions

- **Filter at the parameter values.** After `solve`, every point is evaluated with `dynamics.parameters` substituted,
  as `_sort_points` does, as a complex number per component. It is kept when every component has
  `|Im| <= ZERO * max(1, |value|)`, the module tolerance `ZERO = 1e-9` relative to the size of the value, which keeps
  the irreducible case whose imaginary parts are about `1e-15`. Testing the expression for `I` was rejected, since it
  drops the three real roots inside the cusp.
- **Keep what cannot be evaluated.** A point whose value stays symbolic at the parameter values, because a parameter
  has no value, is kept, as now.
- **No fallback on an empty filter.** When every symbolic root is complex, the result has no fixed points found by
  `solve`, and the numeric search runs as it does when `solve` finds none, so a real root that Sage missed is still
  searched.

## Risks / Trade-offs

- [A symbolic fixed point is reported real at the current parameter values but turns complex at others, such as a
  Cardano root of the cusp when `beta1` changes] → the docstring states that the fixed points are those real at the
  parameter values, and `parameters` gives other values.
- [A root with a tiny genuine imaginary part below the tolerance is kept] → its eigenvalues are those of a nearly real
  point, and the tolerance is the one the classification already uses.
