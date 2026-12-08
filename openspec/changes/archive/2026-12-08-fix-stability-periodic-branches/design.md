## Context

`_find_points` of `src/skcomplex/core/analysis/_stability.py` asks Sage `solve` for the roots of the rates and falls
back to a numeric search only when `solve` finds none. For `Δω + ε sin φ = 0`, `solve` returns the principal branch
`-arcsin(Δω/ε)` alone, so the fallback never runs and the second root of the period is lost. State entries carry an
optional `period`, such as `2π` for an angle, but generic elements such as the Adler phase difference do not set it.

## Goals / Non-Goals

**Goals:**
- Every fixed point in one period for states that enter the rates only periodically, symbolic where `solve` is.
- One report per point modulo the period.

**Non-Goals:**
- Complete enumeration for arbitrary transcendental equations, such as `x = cos x` mixed with polynomial terms, which
  stays with the numeric search and `add-equilibrium-census`.
- Families of fixed points of states that do not enter the rates, which `_is_point` already drops by their free
  parameters.

## Decisions

- **Periodic states.** A state is periodic when its entry has a `period`, or when every rate is unchanged, after
  `simplify_full`, by putting `x + 2π` for the state, and the state appears in a rate. Sage simplifies `sin(x + 2π)` to
  `sin(x)`, so the Adler rate passes this test.
- **Complete the branches by reflection.** For a root `s` of a periodic state with period `T = 2π`, the candidates
  are `s`, `π - s`, `-s`, and `π + s` (the reflections that carry a root of `sin` or of `cos` to the other root of
  the period), and a candidate is kept when every rate vanishes there after `simplify_full` or, when that does not
  decide, numerically within `ZERO` at the parameter values. For Adler, `s = -arcsin(Δω/ε)` gives `π + arcsin(Δω/ε)`,
  the branch the issue expects, while `-s` and `π - s` give the rate `2Δω` and are dropped. Asking Sage with
  `to_poly_solve='force'` was rejected, since it finds the families only with numeric parameters and returns
  integer-parameter families that then need to be cut to one period.
- **One period, as derived.** Candidates that differ by a multiple of `T` at the parameter values are reported once,
  the first one kept. The values are not wrapped into a fixed window, so the symbolic forms stay those that `solve`
  and the reflections give. For several periodic states the candidates are the product of the candidates of each
  state, checked the same way.
- **Numeric fallback per period.** When `solve` finds no root, the numeric search of a periodic state draws its starts
  in one period, `[-π, π)`, and reduces the roots it finds modulo `T` before removing duplicates.

## Risks / Trade-offs

- [With several periodic states the product of the candidates grows as `4^n`] → the candidates are only checked, not
  solved, and the member limit bounds `n`. Above 8 periodic states, the reflections are skipped and the numeric search
  covers the period.
- [The reflections find the other root of `sin` and `cos` but not of every periodic function, such as `sin(2x)`, which
  has four roots per period] → the numeric search over one period complements the symbolic roots when the rates are
  periodic, and its roots are kept when they differ from the symbolic ones modulo `T`.
