## Context

`information` in `src/skcomplex/core/analysis/_information.py` checks `kind_params` against `KINDS`, where `'mutual'`
lists no setting, and validates `method` with `_check_choice` against `JOINT_METHODS` for every kind that has one.
`_compute_pair` sends `'mutual'` to `_mutual_information`, the plug-in `H(X) + H(Y) - H(X, Y)`. The joint kinds reach
`_total(columns, method, n_neighbors)`, which gives in nats the plug-in value through `dit`, `-log det(corr) / 2` for
`'gaussian'`, and the chain of `ennemi.estimate_mi` for `'knn'`.

`ReducingJumpInteraction._jump` in `_reducing.py` sets a ball at level 1 to the top `n_states`, and
`AgeingStepInteraction._step` in `_walks.py` steps up with probability `p / (1 + ups)^nu`. Both are agent rules,
`UpdateLaw`s with `_draws = True`, read by their systems' `_build_system`.

## Goals / Non-Goals

**Goals:**
- The estimators of the joint kinds for the mutual information, with no second implementation.
- Thurner's rules of both processes, next to the current ones, with the current ones as defaults.

**Non-Goals:**
- A `'gaussian'` or `'knn'` method for `'auto-mutual'`, `'active-storage'`, or `'kl-divergence'`.
- Changing the default restart or the rule of `AgeingRandomWalkSystem`, which tutorials and gallery examples read.

## Decisions

- **`method`, not `estimator`.** The issue writes `estimator`, the keyword of 0.9.0. The joint kinds now call the
  setting `method`, so `'mutual'` gains `method` and `n_neighbors`, with the defaults `'plugin'` and 3 of the joint
  kinds. A second name for the same choice would break the one-concept rule.
- **Reuse `_total`.** For `'gaussian'` and `'knn'`, `_compute_pair` returns `_total` of the two columns over
  `log(base)`, the two-variable total correlation, which is the mutual information. `'plugin'` keeps
  `_mutual_information`, so its results do not move.
- **Diagonal.** The plug-in diagonal stays the entropy `H(X)`. For the real methods it is `inf`, since a continuous
  variable has unbounded information with itself, and the Gaussian form would divide by zero. `nan`, the choice of
  the transfer entropy, was rejected: the information of a series with itself is defined, only infinite.
- **Decided (user, 2026-12-07): `restart` of the sample-space-reducing process, with `'top'` the default.** A string
  option `restart` of `ReducingJumpInteraction` and `SampleSpaceReducingSystem`, named after what it chooses and
  checked against the module constant `RESTARTS = ('top', 'random')`, with `'top'` the default, so seeded runs, the
  tutorials, and the gallery keep their results. Neither restart has settings, so there is no `restart_params`. The
  interaction takes it as a keyword-only setting of its `__init__`, and the system passes it on, one name in both.
  `'random'` draws the new level from `integers(1, n_states + 1)`. The exact stationary law gives `p_i i / p_1 = 1`
  for every state with `'random'` and `lam = 1`, and `10` at the top with `'top'` on 10 states, while both agree
  below the top, so the tutorials that read the states below the top are not affected by either choice.
- **Thurner's walk as its own system.** The two ageing walks have different states and parameters, an up count and
  `(p, nu)` against a direction, a hold, and `beta`, so a `rule` setting on one class would leave half of the
  parameters unread in each rule. `PersistentAgeingWalkSystem(BaseSystem)` builds a `System` of one element,
  `PersistentAgeingWalkerElement` with the positions `x`, the directions `d`, the steps left `hold`, the steps taken
  `steps`, and the decisions `decisions`, and one `PersistentAgeingStepInteraction` with `beta`. At every step a walker
  with `hold = 0` draws `d = ±1`, adds one decision, and sets `hold = ceil(steps^beta)`, with `steps` counted from 1;
  every walker then moves by `d` and lowers `hold`. All walkers share the decision times, so `decisions` is the
  `k(t)` of Thurner, and `ln W = decisions ln 2` feeds the `'entropy-class'` kind of `add-cd-entropy-and-exponents`.
- **The current ageing walk.** Its docstring states its rule and its growth `n^(1 / (1 + nu))` and points to
  `PersistentAgeingWalkSystem` for Thurner's walk. Its references drop Thurner et al. 2018, and keep Hanel, Thurner, and
  Gell-Mann 2014 only if that paper states the rule, which task 3.1 checks; the inventory entry drops `Th 6.4.3.1`.
- **Libraries surveyed.** `ennemi` 1.6.0 and SciPy already give the estimators. No library ships these two processes,
  which are a few lines of agent rules.
- **Placement.** The mutual information is step 2, a setting of a core analysis. The walks and the restart are step
  3, recipes of agent rules in `systems/mathematics/stochastic_processes`, where both processes live.

## Risks / Trade-offs

- [The current ageing walk may have no published source once Thurner's section is dropped] → Task 3.1 records what
  Hanel, Thurner, and Gell-Mann 2014 state, and the inventory entry carries the source found, or none with a note.
- [`inf` on the diagonal disturbs plots of the matrix] → The docstring states it, and `np.fill_diagonal` or a mask
  removes it.
