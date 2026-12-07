# Tasks

## 1. Prerequisite

- [ ] 1.1 Check that `system-data-and-run-query` and `add-learning-foundation` are applied, so `identify` reads the
  data of systems, observed runs along `sample` exist, and `observe` and `split_runs` exist, and stop if they are not
- [ ] 1.2 Check whether `add-conditional-transfer-and-discrete-sindy` is applied, and if so rebase the edits of
  `METHOD_PARAMS['sindy']` and `_identify_sparse` on its setting `discrete`

## 2. Settings of sparse identification

- [ ] 2.1 Add `weak`, `subdomains`, and `test_degree` to `METHOD_PARAMS['sindy']` in
  `src/skcomplex/core/experiments/_identify.py` with `pysindy.WeakPDELibrary`, and verify the noisy and noise-free
  Lorenz scenarios in `tests/core/experiments/test_identify.py`
- [ ] 2.2 Add `ensemble` and `drop_terms` with `pysindy.EnsembleOptimizer`, seeded by the `random_state` of
  `identify`, set `inclusion` of `fitted` and the median coefficients, and verify the inclusion, reproducibility, and
  invalid-size scenarios
- [ ] 2.3 Add `parameters`, read from the conditions of observed runs, and `parameter_degree` with
  `pysindy.ParameterizedLibrary`, hold the parameters as values of the surrogate element, set `parameters` of `fitted`,
  and verify the Lorenz over `rho` and run-without-the-condition scenarios
- [ ] 2.4 Share the input declarations of `_identify_modes` with `_identify_sparse` as a private helper of
  `_identify.py`, add `inputs` to `METHOD_PARAMS['sindy']` and read the drive variables of observed runs, set the value
  `inputs`, and verify the forced oscillator and input-driven-by-data scenarios, with the DMD tests still passing
- [ ] 2.5 Verify the swept-parameter-as-a-condition scenario on runs that `observe` builds from the trajectories of
  prepared clones, and raise `ValidationError` naming `observe` when a dict of scores of `sweep` or `ensemble` is given
  as data, verified by the scores-are-not-runs scenario
- [ ] 2.6 Update the docstring of `identify` with the new settings and values of `fitted`, the Equations learned from data
  section of `docs/overview/user_guide/analyse.md`, and the changelog entry for the renamed `features`, and verify the
  doctests run
- [ ] 2.7 Add `learned` to `METHOD_PARAMS['sindy']` and read the `system` of `identify`, evaluating the trained models
  at the states of the data and returning a clone whose interactions are wrapped by a private interaction that
  replaces the recovered calls in their `laws_`, and verify the system-without-learned-functions scenario and, once
  the foundation's `UniversalLotkaVolterraSystem` exists, the interaction-terms-of-Lotka-Volterra scenario, marked slow
- [ ] 2.8 Document the recovery of learned terms in the Equations learned from data section of
  `docs/overview/user_guide/analyse.md`, and extend the gallery example
  `docs/examples/biology/ecology/plot_universal_lotka_volterra.py` with the recovered equation, and verify both run

## 3. Settings of mode decomposition and slow coordinates

- [ ] 3.1 Add `eigenfunctions`, `eigenfunction_errors`, and `valid` to `fitted`, and the setting
  `eigenfunction_tolerance`, from the left eigenvectors, and verify the slow manifold and Duffing scenarios in
  `tests/core/experiments/test_identify.py`
- [ ] 3.2 Fit the readout of the variables, set `readout` of `fitted`, build the lifted system with one `Observable` per
  variable in its `observables`, and verify the lifted run records `x` and `y`
- [ ] 3.3 Add the setting `delays` with stacked lagged states, and verify the sine series and negative-delay scenarios
- [ ] 3.4 Accept a list in the setting `dictionary`, keep the one of smallest error on the held-out samples or runs,
  set `dictionary_errors`, and verify the polynomial choice and zero-validation scenarios
- [ ] 3.5 Document eigenfunctions, delays, and dictionary choice in the user guide with a runnable example, and extend
  `docs/examples/engineering/control/plot_koopman_model_predictive_control.py` or add a slow manifold example that the
  gallery build runs
- [ ] 3.6 Add `deeptime>=0.5.0` to the runtime dependencies in `pyproject.toml` and the Project Profile with its
  release date and licence, and verify `pdm install` resolves and it imports
- [ ] 3.7 Add the kinds `'tica'` and `'vamp'` to `KINDS` of `src/skcomplex/core/analysis/_embedding.py` with `lag` and
  `dimension`, and the fields `timescales`, `singular_values`, and `score` of `EmbeddingResult` on deeptime, and verify
  the two-relaxation-rates and VAMP-of-a-reversible-process scenarios in `tests/core/analysis/test_embedding.py`

## 4. Cluster expansion

- [ ] 4.1 Write the 2D one-particle and centre bases, the charge rule, and the pooled features with pure body orders in
  `src/skcomplex/core/experiments/_cluster_expansion.py`, and verify equivariance, permutation invariance, and vanishing
  of each body order on random environments in `tests/core/experiments/test_cluster_expansion.py`
- [ ] 4.2 Add the 3D heading-frame basis with perpendicular and axial outputs, and verify 3D equivariance on random
  environments
- [ ] 4.3 Read particle snapshots, form environments within `cutoff` and accelerations from velocities, fit with
  `BayesianRidge` and the smoothness prior, and verify the reproducibility and uncertainty scenarios
- [ ] 4.4 Build the result `System` with a 1-body rate law and a private interaction bound with
  `within=Neighborhood('radius', {'radius': cutoff})` for body order 2, and verify the law and system agree within
  1e-8 and the `bird_swarm` pairwise and free-run scenarios
- [ ] 4.5 Add the 3-body and 4-body interactions, whose laws sum the fitted terms with
  `hyperedges(..., size=k, neighborhood=Neighborhood('radius', {'radius': cutoff}))`, and verify the
  `many_body_alignment_swarm` scenario
- [ ] 4.6 Add the method `'cluster_expansion'` to `identify` with its keys in `METHOD_PARAMS`, filling `fitted` of
  the `IdentificationResult`, add the group-without-velocities error and the checks of `method_params`, and verify the
  error scenario in `tests/core/experiments/test_identify.py`
- [ ] 4.7 Document the method `'cluster_expansion'` in the user guide and add a gallery example in
  `docs/examples/biology/collective_behaviour/` that learns the law of a swarm and plots the contribution of each body
  order, and verify the gallery build runs it

## 5. Online and offline activity

- [ ] 5.1 Add `OnlineOfflineActivityNetworkSystem` in `src/skcomplex/systems/social/spreading/_online_offline.py` with
  its stochastic and mean-field forms and its `_horizon`, export it from the subfield, and verify the balance and
  fully mixed scenarios in `tests/systems/social/spreading/test_online_offline.py`
- [ ] 5.2 Verify the weak-form scenario of five noisy mean-field runs in the same tests
- [ ] 5.3 Add `docs/examples/social/spreading/plot_online_offline_activity_network.py` with the stochastic runs, their
  mean, and the weak-form fit, and verify the gallery build runs it
- [ ] 5.4 Add the inventory entry `online_offline_activity_network` under `[social.spreading]` citing 2605.30432, add
  the primitive `learned-interaction-laws` with `change = "extend-law-discovery"`, and verify the inventory check passes

## 6. Checks

- [ ] 6.1 Run `nox` (formatting, ruff, mypy, pydoclint, import contracts, tests of the touched modules, doctests, the
  inventory check, and the strict docs build) and verify every session passes
