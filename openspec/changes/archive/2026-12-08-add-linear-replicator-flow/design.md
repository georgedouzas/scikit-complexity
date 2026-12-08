# Design

## Context

`ReplicatorDynamicsSystem` builds a `StrategyElement` group `population` with the shares `x` and one
`ReplicatorInteraction`, whose fitness is `reduction(s.target.x, weights=payoff)`. `ReplicatorInteraction` states
`dx_i/dt = x_i (f_i - phi)`, so a flow with the mutation terms `sum_j W_ij x_j` does not fit it. The generic
`Interaction(label, roles={'target': ...}, laws=..., params=...)` of the core takes a function of the namespace that
returns laws, and a `RateLaw(s.target.x, g - reduction(g) * s.target.x)` with `g = reduction(s.target.x, weights=W)`
already integrates the flow (checked numerically, see the proposal).

`JainKrishnaSystem._build_system` draws `nx.gnp_random_graph(n_species, p, directed=True)` from `random_state`, puts
it in a `NetworkSpace`, and adds `AutocatalyticGrowthInteraction`, whose laws are the population map
`x <- (x + h sum_{catalysts} x + 1e-6) / total` and five laws of the graph update every `period` steps: a tie draw,
the reset of `fresh`, and the `add-node`, `remove-node`, and `add-edge` requests. An edge from `i` to `j` means that
`j` catalyses `i`, which is the orientation `nx.from_numpy_array(M, create_using=nx.DiGraph)` gives for `M_ij != 0`.

## Goals / Non-Goals

**Goals:**

- One ready-made flow for any matrix with nonnegative off-diagonal entries, so quasispecies and fixed catalytic
  networks are one system.
- A `JainKrishnaSystem` on a given network, with or without the graph updates.

**Non-Goals:**

- A `W` option of `EigenQuasispeciesSystem`. It is a discrete map of a sharp-peak chain, and a given `W` is exactly
  the new system, so a second entry point would duplicate it.
- A core analysis of the Perron eigenvector or of the autocatalytic sets of a graph. Tests and the example compute
  the eigenvector with `numpy.linalg.eig`.
- A continuous-time `JainKrishnaSystem`. The fixed-network attractor of its map and of the flow are the same Perron
  eigenvector, and the flow is `LinearReplicatorSystem`.

## Decisions

- **A new system, not a core interaction.** The flow is built from the public `Interaction` and `RateLaw` with
  `reduction(weights=W)`, so the core has every primitive. One model uses it, so the constitution keeps it inside the
  model package rather than adding a `common` interaction. It lives in a new module
  `src/skcomplex/systems/biology/evolution/_linear_replicator.py`, because it belongs neither to the discrete maps of
  `_prebiotic.py` nor to the evolving networks of `_networks.py`.
- **Name and parameters.** `LinearReplicatorSystem(matrix, *, x=None, label, random_state, until=100, dt=0.1, ...)`.
  `matrix` is the only positional argument, as it has no default. The issue's `W` and `M` are one argument named for
  what it is, and the docstring gives both readings. The matrix is captured by the law function, as
  `ReplicatorDynamicsSystem` captures its payoff, so the element holds only the states `x`.
- **Checks.** `_check` rejects a non-square matrix, a negative off-diagonal entry (the simplex is invariant only for
  a Metzler matrix), and shares of another length, with a negative entry, or a total other than 1 within `1e-9`,
  each with a `ValidationError` naming the system and the parameter.
- **`network` is a string option.** The fixed and the evolving network are variants of one model, so the constitution
  makes them the option `network='evolving' | 'fixed'`, not a boolean. `'fixed'` builds
  `AutocatalyticGrowthInteraction` with a new option `updates=False`, which states only the population map. The
  alternative, `period=None`, would overload a number with a mode.
- **`matrix` replaces the draw.** With a matrix, `_build_system` builds the `NetworkSpace` from
  `nx.from_numpy_array(np.asarray(matrix) != 0, create_using=nx.DiGraph)` and does not draw the graph, and
  `n_species` must equal its size. `p` still sets the links of new species when the network evolves.

## Risks / Trade-offs

- [Stiff or slow convergence when the two largest eigenvalues are close] → The tests pick matrices with a clear gap,
  and the docstring states that the rate of approach is the spectral gap.
- [A reducible matrix has several attractors] → The docstring says that the limit then depends on `x`, and the
  autocatalytic scenario uses a matrix whose largest eigenvalue is simple.
- [The `1e-6` floor of the Jain-Krishna map shifts the fixed point] → The fixed-network scenario compares within
  `1e-3`, well above the floor.

## Migration Plan

None. Both additions are opt-in, and `JainKrishnaSystem` keeps its defaults.
