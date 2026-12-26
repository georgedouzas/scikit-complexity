# Tasks

## 1. Dependencies

- [ ] 1.1 Check that `add-learning-foundation` is applied, so Equinox and the shared Optax loop exist, and stop if it is
  not
- [ ] 1.2 Add `flowjax>=19.2.1` to the runtime dependencies in `pyproject.toml` and the Project Profile, and verify
  `pdm install` resolves and it imports

## 2. Independence proposals in Metropolis sampling

- [ ] 2.1 Add the move `'proposal'` and the keyword `proposal_params` to `MetropolisSolver` in
  `src/skcomplex/engine/solvers/_metropolis.py`, stored unmodified and checked in `_check`, with its docstring and
  doctest, verified by the missing-proposal-settings and bad-proposal-settings scenarios in
  `tests/engine/solvers/test_metropolis.py`
- [ ] 2.2 Add the key `total` to the `objective_params` of `StaticLaw` in `src/skcomplex/components/laws/_static.py`,
  print it over the neighbour table in the compiler, and record `<interaction label>.energy`, verified by
  `tests/components/laws/test_static.py` and the equipartition scenario of the free field in
  `tests/engine/solvers/test_metropolis.py`
- [ ] 2.3 Lower the move `'proposal'` of `MetropolisSolver` and add the proposal path to `MonteCarloKernel`
  in `src/skcomplex/engine/problems/_monte_carlo_kernel.py` with the independence Metropolis rule and the recorded
  acceptance rate, and the validation errors for a missing `total` or another rule, verified by tests of the exact
  proposal and of the wide Gaussian proposal in `tests/engine/solvers/test_metropolis.py`
- [ ] 2.4 Document global proposals and site energies in the lattice systems guide and verify its code blocks run

## 3. Lattice φ⁴ system

- [ ] 3.1 Add `LatticePhi4System` in `docs/examples/physics/statistical_mechanics/plot_phi4.py`, with its element on
  a periodic lattice, its interaction stating the local objective and its `total`, and its tuned `MetropolisSolver`,
  verified by `docs/examples/physics/statistical_mechanics/plot_phi4.py` (free propagator, broken symmetry) and its
  doctest

## 4. Generative sampler

- [ ] 4.1 Add the private flow module with the coupling and spline flows, reverse and forward training on the shared
  Optax loop with validation and early stopping, and the JAX energy over the neighbour table, verified by unit tests on
  a Gaussian target with a known normaliser and by the early-stop-of-forward-training scenario
- [ ] 4.2 Add the flow-matching sampler on Equinox, Diffrax, and the shared loop with exact divergences, verified by a
  test that its log densities of a Gaussian target match the exact ones within 1e-6
- [ ] 4.3 Add `generative_sampler` and `GenerativeSamplerResult` in
  `src/skcomplex/experiments/_generative_sampler.py` with weights, effective sample size, free energy, estimates,
  the learned system with its proposing solver setting, and the errors for a missing `total`, discrete states, and
  reverse flow matching, verified by `tests/experiments/test_generative_sampler.py` and the doctest
- [ ] 4.4 Add the probe tests of the free field (effective sample size, reweighted `φ²`, free energy), of flow matching
  on chain samples, and of flow proposals in a run of the interacting field, marking the 8 × 8 ones as slow
- [ ] 4.5 Export the function and its result from `skcomplex.experiments`, add a section on generative samplers
  to `docs/overview/user_guide/run_experiments.md`, and verify its code blocks run

## 5. Gallery

- [ ] 5.1 Add the gallery example of `lattice_phi4` comparing the autocorrelation of local and flow proposals, verified
  by `gallery_tools coverage --strict` and a run of the example

## 6. Checks

- [ ] 6.1 Run `nox -s checks` and `nox -s tests` with the thread limits set to 1, and verify they pass
