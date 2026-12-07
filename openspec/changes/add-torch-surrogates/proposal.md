## Why

The JAX stack covers point fits, ABC, MCMC, and small learned laws, but the mature tools for neural posteriors, neural
operators, pretrained forecasters, machine-learned interatomic potentials, and physics-informed networks are built on
torch (2508.12939, 2412.10354, 2409.15771, 2401.00096, 2308.08468). The user approved torch as a runtime dependency, so
these methods can wrap the libraries the papers use instead of reimplementing them.

## What Changes

- **Neural calibration.** `calibrate` gains the methods `'npe'`, `'nle'`, and `'nre'` beside its existing methods
  `'local'`, `'global'`, `'abc_smc'`, `'mcmc'`, and `'variational'`. They train a neural posterior, likelihood, or ratio estimator on runs from prior draws
  with sbi. One trained estimator is reused for new observations without new runs (amortized), or refined for one
  observation over sequential rounds (2601.07413). Diagnostics add the expected coverage test (TARP) and the ranks of
  simulation-based calibration, and `posterior_coverage` trains one estimator for every truth. Their settings, `budget`,
  `rounds`, `estimator`, `summary`, and `embedding` with `embedding_params`, are keys of the existing `method_params`
  of `calibrate`, so no keyword is added.
- **BREAKING: `CalibrationResult` gains `estimator`**, the trained estimator of a neural method, `None` otherwise.
- **Neural operators.** `identify` gains the method `'neural_operator'`, beside `'sindy'`, `'dmd'`, `'reservoir'`,
  `'gradient'`, and `'derivatives'` of `add-learning-foundation`, which learns a field-to-field map with neuraloperator (FNO by default, `'kind'` of `method_params`)
  from observed runs or trajectories of a field system, with the conditions of every run as inputs of the map, so
  making a system from data stays one function. Its `IdentificationResult` holds a `system` whose update law steps the
  learned map, on any grid size. Probes: `GrayScottSystem` and `KuramotoSivashinskySystem`.
- **Pretrained forecasts.** New analysis function `pretrained_forecast(source, steps_ahead, ...)` forecasts series
  zero-shot with a
  pretrained Chronos model (chronos-forecasting). Given the true continuation, it reports the error by lead
  time and the valid prediction time through `forecast_skill` of `add-learning-foundation`, and the largest Lyapunov
  exponent and correlation dimension of forecast and truth. Weights download
  from the Hugging Face Hub on first use, and tests never touch the network.
- **Equivariant potentials.** New interaction `EquivariantPotentialInteraction` in
  `skcomplex.systems.general.mechanics` moves the points of a group by the forces of an equivariant many-body network
  potential (mace-torch), pretrained or trained, and `MaceInteraction` in `skcomplex.systems.physics.common.particles`
  loads the published MACE models. It runs with the native particle solvers and in LAMMPS through the `fix external`
  that `LammpsSolver` already uses for laws it cannot translate. It is a recipe of `Interaction` and a `RateLaw`, so it
  stays out of the core, which holds only the bases of interactions.
- **Coarse-grained network potentials.** The method `'force_matching'` of `identify`, from
  `add-neural-particle-simulators`, gains `kind='equivariant'` in `method_params`, which fits an equivariant network potential plus a prior to mapped forces.
- **Physics-informed solver.** New solver `PinnSolver` (deepxde), the `solver` setting of a field system, solves it from
  the rate laws its interactions state by a physics-informed network, with Fourier features and periodic or fixed boundaries (2308.08468). Its inverse mode is
  `calibrate(method='pinn')`, which fits parameters of a field system to sparse observed runs with the same network,
  its settings in `method_params`,
  the main use of physics-informed networks in the review of Cuomo et al. (2201.05624).
- **Systems.** New `MaceWaterSystem` (`mace_water_md`, physics/statistical_mechanics) after 2401.00096, and
  `CgProteinFoldingSystem` (`cg_protein_folding`, physics/soft_matter) after 2310.18278.
- **Dependencies.** torch, sbi, neuraloperator, chronos-forecasting, mace-torch, and deepxde become runtime
  dependencies. torchmd-net is dropped, see design.md. Development and CI install CPU-only torch wheels.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `experiments`: neural posterior, likelihood, and ratio calibration, physics-informed calibration of fields, amortized reuse, sequential refinement, and
  neural coverage diagnostics.
- `data-driven-dynamics`: neural-operator surrogates of field systems as a method of `identify`.
- `trajectory-analysis`: zero-shot forecasts by pretrained models compared by attractor statistics.
- `external-backends`: LAMMPS runs equivariant network potentials.
- `pde-solvers`: the physics-informed network solver.
- `particle-surrogates`: force matching with an equivariant network potential.
- `model-library`: the equivariant network potential interaction, and the MACE water and coarse-grained protein
  systems, with inventory entries and gallery examples.

## Impact

- Core: `src/skcomplex/core/experiments/_calibration.py`, `_coverage.py`, and `_identify.py`, a new private
  `core/experiments/_neural_operator.py`, a new `core/analysis/_pretrained_forecast.py`, `core/experiments/_force_matching.py` (from `add-neural-particle-simulators`), and a new
  `core/engine/solvers/_pinn.py`. `core/engine/solvers/_lammps.py` is only tested, since its `fix external` already
  runs interactions that set accelerations.
- Systems: new modules `general/mechanics/_equivariant_potential.py`, `physics/common/particles/_mace.py`,
  `physics/statistical_mechanics/_mace_water.py`, and `physics/soft_matter/_cg_proteins.py`, with inventory entries
  and gallery examples.
- API: `calibrate` gains four methods, the three neural ones and `'pinn'`, whose settings are keys of `method_params`.
  `identify` gains the method `'neural_operator'`. `CalibrationResult` gains `estimator`.
- Dependencies: torch 2.15.0, sbi 0.27.0, neuraloperator 2.0.0, chronos-forecasting 2.3.2, mace-torch 0.3.17, and
  deepxde 1.15.1, with a CPU-only torch source for the lock file. The install grows by several hundred megabytes on
  CPU and by several gigabytes with the default CUDA wheels on Linux.
- Builds on the methods, priors, result, and coverage of `calibrate` and `posterior_coverage`, already in the code since
  `add-bayesian-calibration` was archived. Depends on `add-neural-particle-simulators` (the method `'force_matching'` of `identify`, particle
  `coarse_grain`), on `system-data-and-run-query`, whose data of systems `calibrate` and `identify` read as observed
  runs, and on `add-learning-foundation`: `identify` and its `IdentificationResult`, validation by `split_runs`,
  and forecasts scored by `forecast_skill`. Torch models train in the loops of their own libraries, the one stated
  exception to the shared Optax loop, which serves JAX models.
