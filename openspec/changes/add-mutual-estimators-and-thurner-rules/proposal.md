## Why

Issue #120 reports three gaps:

- `information(c, kind='mutual', estimator='gaussian')` raises "does not read estimator". The Gaussian estimator
  exists only through `kind='total-correlation'`. Add `estimator` to `kind='mutual'`.
- `AgeingRandomWalkSystem`: its up-probability decays as `p / (1 + k)^nu`, which is not Thurner's `ceil(t^beta)`
  ageing walk (Sec. 6.4.3.1), although the docstring cites Thurner et al. 2018. Document the model, or add Thurner's
  rule.
- `SampleSpaceReducingSystem`: each ball restarts at the top state, so `p_W ≈ p_1` instead of Zipf at the top. Thurner
  restarts at a random state. Document this, or add a `restart='random'` option.

All three still reproduce on the current code.

Mutual information. The setting is named `method` since the refactor `simplify-user-specs`, as for the joint kinds,
and `kind='mutual'` reads none:

```python
rng = np.random.default_rng(0)
x = rng.normal(size=20000); y = 0.6 * x + 0.8 * rng.normal(size=20000)
c = np.column_stack([x, y])
information(c, kind='mutual', kind_params={'method': 'gaussian'})
# AnalysisError: information of kind 'mutual' does not read 'method' in kind_params. It reads no setting.
information(c, kind='total-correlation', kind_params={'method': 'gaussian'}).information  # 0.3183
information(c, kind='total-correlation', kind_params={'method': 'knn'}).information       # 0.3273
information(c, kind='mutual').information  # plug-in on real values: log2(20000) = 14.29 everywhere
```

The exact value is `-log2(1 - 0.36) / 2 = 0.3219` bits. The tutorial on mutual information and transfer entropy works
around this with the two-variable total correlation.

Ageing walk. `AgeingStepInteraction._step` steps up with probability `p / (1 + ups)^nu`, and the docstring of
`AgeingRandomWalkSystem` cites Hanel, Thurner, and Gell-Mann 2014 and Thurner et al. 2018, while the inventory entry
`ageing_random_walk` in `docs/overview/inventory.toml` gives the source `Th 6.4.3.1`. 2000 walkers with `p = 0.5` and
`nu = 1` have 2.52, 9.35, and 31.0 up steps on average after 10, 100, and 1000 steps, the growth `n^(1 / (1 + nu))`
of the docstring. Thurner's walk is another process: after `t` steps the walker draws a direction and keeps it for
`ceil(t^beta)` steps, so it makes `k(t) ~ t^(1 - beta)` decisions, has `W(t) = 2^k(t)` paths, and belongs to the
entropy class `(1, 1 / (1 - beta))`. The tutorial on generalised entropies counts its decisions by hand.

Sample-space-reducing process. `ReducingJumpInteraction._jump` puts a ball at state 1 back at the top state. With 200
balls on 10 states, `lam = 1`, and 2000 steps, the visits relative to state 1 times `i` are
`[1.0, 0.996, 0.998, 1.006, 0.998, 0.994, 0.995, 1.0, 0.991, 10.012]`: Zipf below the top, and the top visited as
often as state 1 (`p_10 = 0.2617`, `p_1 = 0.2614`). The exact stationary law of the chain agrees, and with a restart
at a uniformly random state it is `p_i ∝ 1/i` for every state, the top included. The docstring states Zipf's law
without the exception. The tutorials on scaling laws and generalised entropies note the exception.

## What Changes

- `information(kind='mutual')` reads `method`, `'plugin'` (default), `'gaussian'`, or `'knn'`, and `n_neighbors`, as
  the joint kinds do. The Gaussian and nearest-neighbour values are those of the two-variable total correlation. The
  diagonal is the entropy of a series for `'plugin'`, as now, and infinite for the real methods.
- `SampleSpaceReducingSystem` and `ReducingJumpInteraction` take `restart`, `'top'` (default, the current rule) or
  `'random'`, Thurner's restart at a uniformly random state. The docstrings state that `'top'` visits the top state as
  often as state 1.
- `AgeingRandomWalkSystem` and `AgeingStepInteraction` document their rule as a decaying up-probability distinct from
  Thurner's walk, and drop the citation of that section, here and in the inventory.
- New system `PersistentAgeingWalkSystem` in `mathematics/stochastic_processes`: Thurner's ageing walk with `beta`,
  whose walkers record their position and their number of decisions, with an inventory entry and a gallery example.
- Not breaking: every default keeps its results.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `complexity-measures`: the mutual information takes the estimators of the joint kinds.
- `model-library`: the restart of the sample-space-reducing process, the documented rule of the ageing walk, and
  Thurner's ageing walk.

## Impact

- Code: `src/skcomplex/core/analysis/_information.py` (`KINDS`, `_compute_pair`, the docstring of `information`),
  `src/skcomplex/systems/mathematics/stochastic_processes/_reducing.py` (`ReducingJumpInteraction`,
  `SampleSpaceReducingSystem`), `src/skcomplex/systems/mathematics/stochastic_processes/_walks.py`
  (`AgeingStepInteraction`, `AgeingRandomWalkSystem`, a new element, interaction, and system), and the exports of the
  subfield.
- Tests: `tests/core/analysis/test_information.py`, `tests/systems/mathematics/stochastic_processes/test_reducing.py`,
  and `tests/systems/mathematics/stochastic_processes/test_walks.py`.
- Docs: `docs/overview/inventory.toml`, the gallery examples `plot_sample_space_reducing.py` and
  `plot_ageing_random_walk.py`, a new `plot_persistent_ageing_walk.py`, and the information section of
  `docs/overview/user_guide/analyse.md`.
- No new dependencies.
- Coordination: `extend-network-and-emergence-measures` touches `_information.py` for the transfer entropy, and
  `add-cd-entropy-and-exponents` (#118) can read the decisions of the new walk to estimate its class.
