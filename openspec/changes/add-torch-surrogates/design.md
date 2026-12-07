## Context

See proposal.md for the motivation. `calibrate` already has its `method` argument (`'local'`, `'global'`,
`'abc_smc'`, `'mcmc'`, `'variational'`), priors read from the bounds, the private `_CalibrationObjective` in
`core/experiments/_calibration.py`, posterior fields of `CalibrationResult`, and `posterior_coverage` in
`core/experiments/_coverage.py`, all from the archived `add-bayesian-calibration`. The drafted
`add-neural-particle-simulators` gives the method `'force_matching'` of `identify` in
`core/experiments/_force_matching.py`, with `kind='linear'` and `kind='network'` in `method_params`, and particle mappings in `coarse_grain`. Its network kind holds the learned pair energy as a
`learned_function` of `add-learning-foundation`, and its graph network runs a fitted Python map through an `UpdateLaw`
with a vectorised `Call`, as `identify(method='reservoir')` does with `_ReservoirStep` in
`core/experiments/_identify.py`.

`system-data-and-run-query` and `add-learning-foundation` are prerequisites. Observed runs are the data of systems, an
`xarray.Dataset` or any type `as_dataset` reads, with one run per value of `sample`, NaN where a variable is not
observed, and the roles start, drive, and compare, which `calibrate` and `identify` read. `calibrate` takes `method`
with `method_params`, and frame times come from `horizon` or from the time coordinate of the data. `add-learning-foundation` makes `identify(data, *, system=None, method=..., method_params=None, ...)` the one
function that makes a system from data, returning a frozen `IdentificationResult` whose fields `system`, `scores`,
`fitted`, `training_error`, and `validation_error` are the convention of every function that learns a system, and adds
`split_runs` and `forecast_skill`. Its shared Optax loop and `learned_function` serve JAX models. Torch models stay in
their own libraries.

Pair energies are symbolic today: an interaction bound with `within=` gives its pair energy as `ObjectiveLaw(V(r))`,
from which the engine derives the forces, and `GradientInteraction` of `skcomplex.systems.general.gradients` takes a
Sage expression. `LammpsSolver` in `core/engine/solvers/_lammps.py` translates native pair styles and prints other pair
energies as Lepton expressions. Interactions it cannot translate that only set accelerations already run through
`fix external`, evaluated by the framework. The installed LAMMPS wheel holds ML-IAP but
not the PYTHON package, so `pair_style mliap unified` and `pair_style mace` are not available, while `fix external` with
a callback is. The field systems `GrayScottSystem` (`chemistry/pattern_formation`), `KuramotoSivashinskySystem`
(`physics/fluids`), `HeatDiffusionSystem` (`physics/heat`), and `AllenCahnSystem` (`physics/pattern_formation`) run on
lattices with the spectral and stiff steppers. `lyapunov(kind='largest')` and `scaling(kind='correlation-dimension')`
measure series. `chain_shape` measures chains.

The core holds only `BaseInteraction`, `Interaction`, and the interactions the engine reads by type, and every recipe of
core laws lives in `skcomplex.systems.general` when several fields share it, or in the `common` package of one field.
The engine never names a class of the systems packages.

## Goals / Non-Goals

**Goals:**
- Wrap the torch libraries of the papers behind the existing public verbs and functions: `calibrate`, analysis
  functions with frozen results, interactions of the systems packages, and solvers that are settings of a system. No
  estimator classes.
- Every learned or pretrained object ends as a runnable `system` or as a field of a frozen result.
- Tests run offline, on CPU, in seconds, with small untrained or tiny networks.
- Reuse the blocks of `add-learning-foundation` for data, splits, and forecast scores, so the torch methods differ from
  the JAX ones only in the model they wrap.

**Non-Goals:**
- GPU tuning. Every function takes `device='cpu'` and accepts `'cuda'` or `'mps'`, but CI runs on CPU.
- Panda (2505.13755), which is not on PyPI. Chronos covers the zero-shot forecasts of 2409.15771.
- Neural operators on meshes (GINO). Only regular lattices.
- Training foundation potentials. `MaceWaterSystem` loads a published model, and only coarse-grained networks are
  trained here.
- Torch backends for the engine. Torch runs only inside the wrapped libraries and their callbacks.
- Torch modules as learned functions of laws. A torch model that a law must call stays behind a vectorised `Call`,
  and training torch models on the shared Optax loop is not possible, so each library trains with its own loop.

## Decisions

### Dependencies

Checked on PyPI on 2026-11-08, with the requirements each release declares.

| Library | Version | Released | Status |
| --- | --- | --- | --- |
| torch | 2.15.0 | 2026-10-28 | Added |
| sbi | 0.27.0 | 2026-08-04 | Added |
| neuraloperator | 2.0.0 | 2025-10-22 | Added |
| chronos-forecasting | 2.3.2 | 2026-09-08 | Added |
| mace-torch | 0.3.17 | 2026-10-27 | Added |
| deepxde | 1.15.1 | 2026-11-02 | Added |
| torchmd-net | 3.1.0 | 2026-10-19 | Dropped |

- **All fit the current pins.** numpy: chronos-forecasting needs `numpy<3`, matscipy (from mace-torch) needs
  `numpy>=2.0`, and the rest are unbounded, so `numpy>=2.1.0` holds. scikit-learn: sbi, skorch, and scikit-optimize
  0.10.2 (from deepxde) accept `scikit-learn>=1.5.1`. matplotlib: the project has no runtime pin, and sbi,
  neuraloperator, deepxde, mace-torch, and ase need it unpinned (ase `>=3.5.2`), so it becomes a transitive runtime
  dependency. torch needs `sympy>=1.13.3` and `networkx>=2.5.1`, which the passagemath stack and `networkx>=3.3`
  allow. Every library supports Python 3.12 to 3.14, and the compiled transitive packages (matscipy, lmdb, orjson) ship
  cp314 wheels for macOS arm64 and Linux x86_64.
- **torchmd-net is dropped.** Its 3.1.0 release is an sdist only. Installing it compiles torch C++ and CUDA extensions,
  which needs a compiler and torch at build time and fails under the isolated builds of pip and pdm. It also pulls
  `warp-lang` (28 to 150 MB per platform), `torch_geometric`, and `lightning`. Its role, a learned force field fitted
  by force matching (2310.18278), is taken by mace-torch through `kind='equivariant'` of the method `'force_matching'`, so one torch
  potential library serves both the atomistic and the coarse-grained probes.
- **neuraloperator does not declare torch** and pulls `wandb`, `tensorly`, `tensorly-torch`, `configmypy`, `zencfg`,
  and `h5py`. torch is declared by this project, so the wrapper never relies on it implicitly.
- **Stale transitive packages.** nflows 0.14 (2020-12, from sbi), tensorly-torch 0.5.0 and configmypy 0.2.0
  (2024-06, from neuraloperator), e3nn 0.4.4 (2021-12, pinned exactly by mace-torch), torch-ema 0.3 (2021-11, from
  mace-torch), and scikit-optimize 0.10.2 (2024-06, from deepxde) are past the 24-month limit of
  `dependency-freshness`. They are not direct dependencies. The Project Profile of the constitution records them as
  exceptions with the next review at the next minor release, since dropping them means dropping the library the
  papers use.
- **e3nn is pinned to 0.4.4 by mace-torch.** No other dependency needs e3nn today, so nothing conflicts, but a future
  dependency on e3nn 0.5 or later cannot be added while mace-torch keeps the pin. Recorded as a risk.
- **Install size and CPU-only wheels.** The torch wheel is 139 MB on macOS arm64, which runs on CPU and MPS. On Linux
  the PyPI wheel is about 540 MB and pulls CUDA 13 libraries (`cuda-toolkit`, `nvidia-cudnn-cu13`, `nvidia-nccl-cu13`,
  `nvidia-cusparselt-cu13`, `nvidia-nvshmem-cu13`) and `triton`, several gigabytes in all. There is no torch wheel for
  Intel macOS, so the classifiers and the install guide say macOS on Apple silicon. Package metadata cannot choose the
  CPU variant, so: `pyproject.toml` adds a `[[tool.pdm.source]]` named `pytorch-cpu` at
  `https://download.pytorch.org/whl/cpu` with `include_packages = ["torch"]`, so the lock file, nox, and CI install
  the CPU wheel (about 190 MB on Linux x86_64). The install guide tells users without a GPU to install torch from the
  CPU index before the package, and users with a GPU to keep the default wheel.

### Neural calibration

- **Settings in `method_params`.** The settings of the neural methods are keys of the existing `method_params` of
  `calibrate`, checked with the settings of the other methods by `get_method_params`, with errors that name
  `calibrate`, `method_params`, and the key: `budget`, the number of runs from prior draws, `rounds`, 1 by default,
  `estimator`, the `estimator` of an earlier `CalibrationResult` or `None`, `summary`, a function of a trajectory that
  returns a vector, or `None` for the compared series at the data times, and `embedding`, `None`, `'mlp'`, or `'cnn'`,
  with `embedding_params`, the settings of the embedding network. No keyword of `calibrate` is added, so the variant
  and its settings stay one option and one dict, as the constitution makes variants.
- **Methods of the same argument.** `'npe'`, `'nle'`, and `'nre'` join the table of method and loss pairs of
  `calibrate`, each accepting only `loss='squares'` there, read as the summaries being compared. They
  map to `sbi.inference.NPE`, `NLE`, and `NRE`. Alternative: a separate `neural_calibrate`, rejected because the result,
  the priors, and the objective are shared.
- **Simulator.** `_CalibrationObjective` gains a method that maps a batch of parameter vectors to summaries. It clones
  the system, sets every vector through `set_params`, prepares, and simulates, with the batch spread over the executors
  of `core/experiments/_runs.py`, and returns a float32 torch tensor. Runs that fail
  return NaN, and sbi drops them.
- **Priors.** The SciPy priors of the bounds map to `torch.distributions` (`Uniform`, `Normal`, `LogNormal`, `Beta`,
  `Gamma`, `Exponential`) joined by `sbi.utils.MultipleIndependent`. Any other family raises `ValidationError` naming
  the supported ones.
- **Sampling.** NPE samples the flow directly, with rejection of draws outside the prior support. NLE and NRE sample
  through sbi's MCMC with the slice sampler, seeded from `random_state` by `torch.manual_seed` inside a
  `torch.random.fork_rng` block, so the caller's torch state is unchanged.
- **Amortization and rounds.** `estimator` holds the trained sbi posterior together with the parameter names and the
  summary length. With `'budget': 0` the call only conditions it on the new
  data. With `rounds` above 1 the proposal of every
  later round is the posterior at the observed data, as in sequential NPE (2601.07413, 2411.17337), and the result is
  marked as tied to that data. A pretrained estimator with a positive budget continues training on new runs from its
  posterior, which is the test-time adaptation of 2601.07413 in its simplest form.
- **Embeddings.** `embedding='mlp'` and `'cnn'` use `sbi.neural_nets.embedding_nets.FCEmbedding` and `CNNEmbedding`
  on the series at the data times. Learned summaries are what 2508.12939 recommends when no expert summary exists.
- **Diagnostics.** The training and validation losses come from the inference object. `posterior_coverage` with a
  neural method trains once on `budget` runs and conditions on every truth, and adds the TARP curve from
  `sbi.diagnostics.run_tarp` and the ranks from `run_sbc`. The `predictive` checks of `CalibrationResult` apply unchanged.
- **Result.** `CalibrationResult` gains `estimator: object | None`. Pickling the result pickles the estimator, as sbi
  supports.

### Neural operators

- **A method of `identify`.** Decided on 2026-12-07. A neural operator makes a runnable system from runs, which is what
  `identify` does, so it is the method `'neural_operator'` of `identify(data, method=..., method_params=...)` beside
  the surrogate methods `'sindy'`, `'dmd'`, and `'reservoir'` and the fits `'gradient'` and `'derivatives'` of
  `add-learning-foundation`, a sixth method and not a function of its own. It builds a surrogate from the data alone and
  refuses `system`, as the other surrogate methods do. A separate analysis `neural_operator` was rejected as a second
  way of making a system from data, with its own result and its own split.
- **Settings.** Keys of `method_params`, checked by `get_method_params`: `kind`, `'fno'` by default, `'tfno'`, or
  `'uno'`, from `neuralop.models`, as `'reservoir'` takes `kind`; `lead`, the samples between input and target, 1;
  `modes`, 16; `width`, 64; `layers`, 4; `epochs`, 200; `batch_size`, 16; `optimizer_params`, the settings of torch's
  Adam, a learning rate of 1e-3 by default; and `device`, `'cpu'`. The keywords of `identify` keep their meaning:
  `variables` names the fields, `validation` holds out the last share of the times of every run, `scoring` scores the
  predictions `lead` samples ahead on them, `label` names the element of the surrogate, and `random_state` seeds the
  weights and the batches.
- **Data.** Observed runs whose variables are fields on one lattice, a trajectory of a field system, or a list of
  them, read as `identify` reads every method. Variables over `sample` without `time`, such as a parameter driven with
  one value per run, are the conditions of the runs, read as inputs of the map. The runs of many parameter values are
  the trajectories of prepared clones, since `sweep` returns scores and keeps no trajectory.
- **Training.** Pairs of frames `lead` samples apart, stacked over the training times of every run, with fields as
  channels and conditions as constant extra channels. A plain torch loop with Adam and the relative L2 loss of
  `neuralop.losses.LpLoss`. Alternative: neuraloperator's `Trainer`, rejected because it is tied to its config files
  and to wandb logging.
- **System.** As for `'reservoir'`, a private `_OperatorStep` of `core/experiments/_neural_operator.py` holds the
  network and its normalisation. The result's `system` is a private ready-made system whose model parameters are
  `shape` and the conditions, and whose `_prepare` sets `system_` to a `System` of one `Element` placed on a
  `LatticeSpace` of that shape with `space=` and one `Interaction` whose `UpdateLaw` per field calls the step through
  a vectorised `Call`. Its time is discrete, since its laws are updates. The conditions are parameters of that
  interaction, read by the step. Changing `shape` through `set_params` runs a Fourier operator on another grid, which
  is the discretisation convergence of 2412.10354. A forecast is a run of that system, `system.prepare().simulate(horizon)`,
  so the earlier keyword `horizon` and the field `forecast` are dropped.
- **Result.** The `IdentificationResult` of every method: `system`, `labels`, the fields, `states`, `scores`,
  `training_error`, `validation_error`, and `fitted`, which holds `network`, `parameters`, the names of the
  conditions, and `lead`. The class `NeuralOperatorResult` of the earlier draft is dropped.

### Pretrained forecasts

- **Function.** `pretrained_forecast(source, steps_ahead, *, variables=None, context=512, model='amazon/chronos-bolt-small',
  quantiles=(0.1, 0.5, 0.9), truth=None, threshold=30.0, device='cpu')` in `core/analysis/_pretrained_forecast.py`,
  with `chronos.BaseChronosPipeline.from_pretrained`. `steps_ahead` is the number of samples forecast past the end of
  the source, the name `identify` and `make_arrays` give a count of observation steps, since `horizon` names the frame
  times of a run. Variables are forecast one by one, channel-independent, as in
  2409.15771. Chronos-Bolt small is the default because it is fast on CPU and permissively licensed. Any Chronos or
  Chronos-2 name or path is accepted.
- **Comparison.** With `truth`, `forecast_skill(forecast, truth, metric='smape', threshold=threshold)` of
  `add-learning-foundation` gives the symmetric mean absolute percentage error per step and the valid prediction time,
  the first step where it exceeds `threshold` percent (2409.15771), so no error is computed here. The attractor statistics reuse
  `lyapunov(kind='largest')` and `scaling(kind='correlation-dimension')` on forecast and truth, so no measure is
  duplicated.
- **Weights and the network.** A named model downloads into the Hugging Face cache on first use. When the hub is
  offline and the model is missing, the hub error is caught and re-raised as `AnalysisError` naming the model and the
  cache. Tests never reach the network. A test fixture builds a tiny Chronos-Bolt model from a config with random
  weights, saves it to a temporary directory, and passes its path as `model`. The nox test sessions set
  `HF_HUB_OFFLINE=1`. One slow test uses the real default model and is skipped unless it is already in the cache. The
  gallery example downloads the default model once, which the docs build caches.
- **Result.** `PretrainedForecastResult` holds `forecast`, `quantiles`, `model`, `context`, and with `truth` also
  `skill`, the `ForecastSkillResult` of the comparison, and `attractor`, a mapping of the largest exponent and the correlation dimension of forecast
  and truth.

### Equivariant potentials

- **Shared recipe.** Both new systems drive one new interaction, `EquivariantPotentialInteraction`, in
  `systems/general/mechanics/_equivariant_potential.py`, beside `EulerLagrangeInteraction`, since atomistic physics,
  chemistry, materials, and coarse-grained biomolecules share it. It is the numeric counterpart of
  `GradientInteraction`: arguments `label`, `target` (a `Role`), `network` (a path to a saved model or a loaded torch
  module), `kinds` (one integer per member), and `divisor`. Its `_prepare` sets `laws_` to one `RateLaw` on the second
  derivative `x.diff(t, 2)` of the positions of its target, whose value is a vectorised `Call` that builds the
  neighbour graph within the network's cutoff by the minimum image, evaluates the potential, and returns minus its
  autograd gradient over the divisor. The potential is recorded as an observable. It is a recipe of core laws, so it
  stays out of the core. Alternative: a symbolic pair energy or `GradientInteraction` potential, rejected because a
  network is not an expression, as `add-neural-particle-simulators` found for its graph network.
- **Field case.** `MaceInteraction` in `physics/common/particles/_mace.py` is a subclass that takes chemical symbols
  and a published model name (`'mace-mp-0-small'` by default) and loads it with `mace.calculators.mace_mp`, mapping
  symbols to kinds. Both new systems are physics, so the case lives in the field's `common`.
- **Evaluation.** The network runs in float64 on CPU by default, so energy drift and the LAMMPS comparison meet tight
  tolerances. MACE takes the positions, the cell, the periodic flags, and one-hot kinds in its `AtomicData` layout,
  built from NumPy arrays without ASE in the loop.
- **LAMMPS.** `LammpsSolver` already runs every interaction that only sets accelerations and has no native style
  through `fix external`, so it runs this interaction with no change and without naming it. Its callback reads the
  positions, calls the same `Call`, and writes the gradient back as per-atom values, while LAMMPS keeps the
  integrator, the thermostat, and the translated pair styles. This change only tests it. Alternatives: `pair_style mace` and `pair_style mliap unified`, which
  need a LAMMPS built with libtorch or with the PYTHON package. The wheel has neither.
- **Coarse-grained fits.** `identify(data, method='force_matching', method_params={'kind': 'equivariant', ...})` builds a small MACE model (`mace.modules.MACE`, two
  interaction layers, few channels, cutoff from the argument) with one kind per bead type and trains it on the mapped
  forces with a force-only loss in a plain torch loop, beside the repulsive prior `(σ / r)^12` of the network kind of
  `add-neural-particle-simulators`. The core cannot import `EquivariantPotentialInteraction` of the systems packages, so the result system holds
  an `Interaction` whose `RateLaw` calls a private `_EquivariantForces` of `core/experiments/_force_matching.py`, as
  `reservoir` holds `_ReservoirStep`, and an `Interaction` bound with `within=` whose pair energy `ObjectiveLaw` is the
  prior. `fitted` of the result also holds the fitted `network`, which `EquivariantPotentialInteraction` takes. Alternative:
  mace-torch's training script, rejected because it reads files and a command line.

### Physics-informed solver

- **Solver.** `PinnSolver` in `core/engine/solvers/_pinn.py`, a solver of field systems with rate laws on rectangular
  lattices in one or two dimensions, given as the `solver` setting of the system, as `System(..., solver=PinnSolver())`
  or `HeatDiffusionSystem(solver=PinnSolver())`, with arguments `layers=(64, 64, 64, 64)`, `fourier_features=0`, `iterations=10000`,
  `refine=True` (L-BFGS after Adam), `collocation=4096`, `device='cpu'`, and `random_state=None`. It uses deepxde's
  `TimePDE`, `GeometryXTime`, `IC`, `DirichletBC`, and `PeriodicBC`, and returns frames at the requested times on the
  system lattice.
- **Backend.** deepxde reads its backend once at import from `DDE_BACKEND`. The solver module sets
  `os.environ['DDE_BACKEND'] = 'pytorch'` before it imports deepxde, and raises `SolverError` if deepxde was already
  imported with another backend. The constitution forbids hidden global state, so the solver docs say this
  explicitly.
- **Residuals from the declared laws.** A private `_PinnResidual` walks the compiled field laws of the problem and
  prints each rate expression to torch through a subclass of `ExpressionPrinter` of
  `core/engine/problems/_expression_printer.py`. `partial(u, k)` becomes `dde.grad.jacobian` and `laplacian(u)` the sum
  of `dde.grad.hessian` diagonals. Noise, jump, update, constraint, event, and objective laws and callable values are
  rejected in the solver's support check, which `prepare` runs, as `LammpsSolver` rejects unsupported laws.
- **Fourier features** follow 2308.08468 as a fixed random feature layer applied to the space inputs through
  deepxde's `apply_feature_transform`. Causal weighting is left out, see the open questions.
- **Inverse mode.** `calibrate(method='pinn')` builds the same network and residuals for a field system, with the
  settings of the solver, `layers`, `fourier_features`, `iterations`, `refine`, `collocation`, and `device`, as keys of
  `method_params`, declares the calibrated parameters as `dde.Variable` within their bounds, adds the observed values
  of the data, variables bound with the role compare at their sites and times, as `PointSetBC` constraints, and trains both, after the inverse problems of Cuomo et al. (2201.05624, sect. 2.4). The
  result holds the trained values as the estimates and the loss history as diagnostics, with no posterior. It is a
  method of `calibrate` and not an option of the solver, since fitting parameters to data is an experiment.
- **Probes.** `HeatDiffusionSystem` and `AllenCahnSystem` in one dimension for the tests. A short window of
  `GrayScottSystem` and of `KuramotoSivashinskySystem` in the gallery, compared with the spectral run.

### Systems

- **`MaceWaterSystem`** in `physics/statistical_mechanics/_mace_water.py`, next to the Lennard-Jones gases. Arguments
  `n_molecules=32`, `density=0.997` (g/cm³), `temperature=300.0`, `friction=0.01` (1/fs), `model='mace-mp-0-small'`,
  `random_state`, and `label`. Molecules start on a cubic lattice with the experimental geometry. One group of atoms
  with masses per kind, a `MaceInteraction`, and the Langevin thermostat of `physics/common/particles`. MACE-MP-0 is the
  model of 2401.00096 and is MIT licensed, unlike MACE-OFF. The tags hold `stochastic` through the noise law of the
  thermostat.
- **`CgProteinFoldingSystem`** in `physics/soft_matter/_cg_proteins.py`. Arguments `resolution='coarse'`,
  `temperature`, `network=None`, `random_state`, and `label`. The fine resolution is a native-centric model of
  chignolin with a backbone and a side-chain bead per residue, harmonic bonds and angles, and Lennard-Jones 12-10
  native contacts, run with Langevin dynamics. It is the reference that the coarse model is fitted to, standing in for
  the all-atom data of 2310.18278. The coarse resolution keeps one bead per residue with bond, angle, and repulsion
  priors, the repulsion an interaction with `within=` whose pair energy is an `ObjectiveLaw`, and adds an
  `EquivariantPotentialInteraction` when `network` is given. The native coordinates of the ten
  residues are a small data file of the module, read with `importlib.resources.files`. No Biopython is needed, so the
  molecular-structures extras stay optional, and `chain_shape` measures both resolutions.

### Torch models train in their own loops

Decided on 2026-12-07, closing the question that `add-learning-foundation` left to this change. sbi, neuraloperator,
mace-torch, and deepxde train in their own torch loops, since the shared Optax loop differentiates JAX functions only.
What is shared is the data, the splits of `split_runs`, the result of `identify`, and the scores of `forecast_skill`,
so a torch method differs from a JAX one only in the model it wraps and the loop that trains it.

### Fit with system data and the one `identify`

Written on 2026-12-07. The earlier draft read a frozen record of observed runs from the foundation, which is gone:
observed runs are now the data of systems. The vectorised call of a law is the value `Call`. The new arguments of `calibrate` became keys of
`method_params`, the analysis `neural_operator` became the method `'neural_operator'` of `identify`, and the forecast
length of `pretrained_forecast` became `steps_ahead`. No requirement of this change is MODIFIED, so it shares no block
with `system-data-and-run-query`.

## Risks / Trade-offs

- [The install grows by several gigabytes on Linux with the default CUDA wheel] → the CPU source in the lock file, the
  install guide, and the size stated in the changelog.
- [Importing torch adds about a second to `import skcomplex.core.analysis`] → the torch modules import it at their top
  like every other library. A task measures the import time before and after and records it in the changelog.
- [torch and JAX both start thread pools] → the tests cap threads with `OMP_NUM_THREADS` and `torch.set_num_threads`
  in the nox sessions, as for NUMBA and BLAS.
- [sbi trains slowly for large budgets] → the tests use budgets of a few hundred runs and small flows, and mark the
  calibration scenarios of the spec as slow.
- [Pretrained forecasts depend on a remote hub] → offline tests with a tiny saved model, and a clear `AnalysisError`.
- [The e3nn pin of mace-torch blocks newer e3nn] → recorded. If another library needs e3nn 0.5 or later, the fallback
  is to keep mace-torch and wait for its release, since no other library offers MACE-MP-0.
- [Stale transitive packages] → recorded exceptions with a review date in the Project Profile.
- [PINN accuracy depends on training] → the tests use smooth short problems with loose tolerances. The solver docs say
  PINNs are not a replacement for the spectral steppers on chaotic fields.
- [The LAMMPS callback copies positions every step] → accepted. The network evaluation dominates the cost.
- [`CalibrationResult` gains a field] → breaking for positional construction only, recorded in the changelog.

## Migration Plan

No data migration. Calls without the new methods keep their results. The changelog names the new field of
`CalibrationResult`, the new methods of `calibrate` and `identify`, the new runtime dependencies, the install size,
and the CPU-only install steps.

## Open Questions

- `EquivariantPotentialInteraction` lives in `skcomplex.systems.general.mechanics`, so the method `'force_matching'` of the core
  builds its result system with a private callable of its own, and the evaluation of an equivariant network is written
  twice. The alternative is a public law function of `skcomplex.core.components.laws.utils` that evaluates a network
  potential, which both would call. To be decided before the interaction is built.

- Causal training weights of 2308.08468 are not part of deepxde. They can be added later as a solver option without
  changing the specs.
- Chronos-2 handles several variables jointly. If it proves better than channel-independent forecasts on the dysts
  systems, it can become the default model without changing the specs.
