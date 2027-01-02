# Tasks

## 1. Prerequisite

- [ ] 1.1 Check that `system-data-and-run-query` and `add-learning-foundation` are applied, so the data of systems,
  `learned_function`, the shared loop, and `identify(method='gradient')` exist, and stop if they are not

## 2. Doses on JAX

- [ ] 2.1 Pass the breakpoints of pulse inputs and the times of drive data as `jump_ts` through the shared Diffrax
  constants of `src/skcomplex/engine/solvers/_gradient_descent.py`, and verify the existing tests in
  `tests/engine/solvers/test_gradient_descent.py` and `tests/experiments/test_identify.py` still pass
- [ ] 2.2 Verify the dosing schedule and gradient-through-doses scenarios with `DosingInteraction` of
  `shared/biology/pharmacokinetics` on the NumPy and JAX backends as checks of a gallery script that uses it

## 3. Mixed effects

- [ ] 3.1 Add the key `individual` to the `method_params` of `identify(method='gradient')` with Gaussian priors, checked
  with the other keys, and the field `effects` of `IdentificationResult`, and verify the prior-not-positive scenario
  and the recovery of effects on a small group whose concentrations, doses, and covariates are data over `member`, in
  `tests/experiments/test_identify.py`
- [ ] 3.2 Verify the later-samples-held-out scenario, with `validation` holding out the last times of every patient
- [ ] 3.3 Verify that `identify` with `'trained': ()` keeps the shared values and fits only the effects of new members
- [ ] 3.4 Document mixed effects, covariate maps, and refits of new members in the calibrate page of the user guide,
  beside `identify`, with runnable examples

## 4. Pharmacokinetic systems

- [ ] 4.1 Add `TacrolimusPopulationPKSystem` in `docs/examples/biology/physiology/plot_tacrolimus.py` with the linear
  and saturable forms, dosed by `DosingInteraction` with drive data of the dose per patient, and verify the
  superposition, covariate, and reproducible population scenarios in the Checks cell of
  `docs/examples/biology/physiology/plot_tacrolimus.py`
- [ ] 4.2 Add the latent form of the tacrolimus system with its learned rate and readout, and verify it compiles on JAX
  and runs on NumPy
- [ ] 4.3 Add `OralIVPKHybridSystem` in `docs/examples/biology/physiology/plot_oral_iv_pharmacokinetics.py` with the
  reference and learned forms, moving any component shared with the tacrolimus system to
  `shared/biology/pharmacokinetics`, and verify the bioavailability and untrained learned form scenarios in the Checks
  cell of `docs/examples/biology/physiology/plot_oral_iv_pharmacokinetics.py`
- [ ] 4.4 Verify the covariate map scenario on held-out compounds and the population clearance, three-sample exposure,
  and misspecified elimination scenarios, with groups and epochs small enough for the test suite
- [ ] 4.5 Add `docs/examples/biology/physiology/plot_tacrolimus_population_pk.py` with the population fit and the
  exposure of new patients, and `plot_oral_iv_pk_hybrid.py` with the learned bioavailability, and verify the gallery
  build runs them

## 5. Neural cellular automaton

- [ ] 5.1 Verify that `learned_function` lowers on the sites of a lattice with `convolve` inputs on JAX and NumPy, with
  a test of a one-layer network over the identity and Sobel perception of a 16 by 16 field in
  `tests/components/laws/utils/test_learned.py`
- [ ] 5.2 Add `GrowingNeuralCellularAutomatonSystem` in
  `docs/examples/computer_science/automata/plot_growing_neural_cellular_automaton.py`, and verify the untrained-network
  and dead-cells scenarios in the Checks cell of
  `docs/examples/computer_science/automata/plot_growing_neural_cellular_automaton.py`
- [ ] 5.3 Verify the training scenario on JAX with `identify(method='gradient')`, marked slow
- [ ] 5.4 Train and grow the synthetic ring in the gallery script
  `docs/examples/computer_science/automata/plot_growing_neural_cellular_automaton.py`, after 2509.11131, and verify the
  gallery build passes

## 6. Checks

- [ ] 6.1 Run `nox` (formatting, ruff, mypy, pydoclint, import contracts, tests of the touched modules, doctests, the
  gallery run, and the strict docs build) and verify every session passes
