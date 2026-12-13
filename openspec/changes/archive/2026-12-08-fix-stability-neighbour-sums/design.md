## Context

The compiler lowers a neighbour reduction such as `neighbors(d * (other.x + 1))` into a `NeighborhoodKernel` of
`problem.neighbourhoods`, whose placeholder `_neighbours_<n>` the laws read, with its `kind`, `argument`, `weight`,
optional `coefficients`, and the `NeighborSearch` of the neighbours of every member (`indptr`, `indices`).
`_Expansion` of `src/skcomplex/core/analysis/_groups.py` writes `problem.reductions` out per member but not
`problem.neighbourhoods`, so the placeholder stays a free symbol in every member's rate. `diff` treats it as a constant,
which drops `d A` from the Jacobian, and `_numeric_points` cannot evaluate it, which raises the `TypeError`. A point is
a mapping from component name to value, and `_eigenvalues_at` looks up `point[name]` for every component name, which
raises the `KeyError` for a group state given by name.

## Goals / Non-Goals

**Goals:**
- Exact symbolic Jacobians of rate laws with neighbour sums on fixed graphs of at most `MEMBER_LIMIT` members.
- No silently wrong result: any placeholder left in an expanded rate is an `AnalysisError`.

**Non-Goals:**
- A numerical Jacobian by finite differences of the compiled right-hand side for systems without a symbolic one, which
  the issue suggests. `add-equilibrium-census` plans the numeric drift and Jacobian of the compiled problem, with no
  member limit and for callable laws, and this change does not duplicate it.
- Neighbour reductions with no explicit symbolic form: `max`, `min`, `argmax`, the component and shortest-path kinds,
  and hyperedge reductions.

## Decisions

- **Expand neighbourhoods in `_Expansion`, beside the reductions.** For a reader member `i`, the placeholder becomes
  `Σ_{k in indptr[i]:indptr[i+1]} c_k w_k a_k`, with `a_k` and `w_k` the argument and weight with the symbols that
  `reads` marks per member put for those of neighbour `indices[k]`, `c_k` the coefficient or 1, divided by the count
  for `'mean'` and by the summed weights for `'normalized-mean'`, and the count of neighbours for `'count'`. Reusing the
  `_read_symbol` path of reductions keeps one way of naming member symbols. Expanding in the compiler was rejected,
  since the runtime needs the kernel for speed.
- **Fixed graphs only.** The search is read once, from the prepared problem. A search whose method follows positions,
  or a network whose links are states, changes the neighbours with the state, and raises `AnalysisError`.
- **Guard against leftovers.** After expansion, `_get_dynamics_of` checks the rates for any `_neighbours_<n>` or
  reduction placeholder and raises `AnalysisError` naming the reduction, which replaces the role of the former
  `has_group_sums` check for these kernels.
- **Group states in points.** Before the points are used, a key that is a group state name with a sequence value is
  split into its component names, row by row. The given point is returned in `fixed_points` with component keys, so
  the result has one form whichever form was given.

## Risks / Trade-offs

- [Dense graphs near `MEMBER_LIMIT` give long sums and slow Sage solves] → the member limit already bounds the size,
  and `points` skips the solve.
- [Sage finds no closed form for the coupled cubics of the cascade, so the fixed points come from the numeric search of
  50 starts, which may miss some] → the result is as for other systems, and `add-equilibrium-census` brings the
  deflated search.

## Implementation notes (2026-12-07)

- **Symbolic solve limit.** Without `points`, Sage's `solve` did not return on the four coupled cubics of the cascade.
  `stability` now skips the symbolic solve when the Bézout bound of polynomial equations, the product of their total
  degrees in the states, is above `SOLVE_LIMIT = 32`, and goes straight to the numeric search. The cascade (bound 81)
  then gives 6 fixed points in about 40 seconds.
