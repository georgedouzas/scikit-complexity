# Design

## Context

- The archived `simplify-user-specs` replaced the former analyses of sparse identification, mode decomposition, and
  reservoirs by one experiment, `identify(data, *, method='sindy', method_params=None, variables=None, scoring=None,
  validation=0.2, dt=1.0, label='surrogate', random_state=None, verbose=0)` in
  `src/skcomplex/core/experiments/_identify.py`. The settings of every method are listed in `METHOD_PARAMS` and checked
  by `get_method_params`: `'sindy'` takes `degree`, `threshold`, and `alpha`, and `'dmd'` takes `rank`, `dictionary`,
  and `inputs`. `add-learning-foundation` makes it return a frozen `IdentificationResult` for every method, in place
  of the dict of today, with `system`, `labels`, `states`, `scores` on the samples held out at the end of every run,
  `training_error`, `validation_error`, and `fitted`, the fitted values of the method by name: `features` and
  `coefficients` for SINDy, and `eigenvalues`, `modes`, `amplitudes`, `generator`, `input_generator`, `operator`,
  `input_matrix`, `dictionary`, and `inputs` for DMD.
- `_identify_sparse` builds one `pysindy.SINDy` with `STLSQ` and `PolynomialLibrary` and turns the coefficients into
  rate laws with `_get_sparse_laws` and `_build_system`. It already pools a list of runs in one fit. `_identify_modes`
  fits exact DMD with control on pairs of samples of the lifted runs, and with a dictionary the states of the system
  are the observables. The system is a `System` of one private `_SurrogateElement`, whose values are the states and the
  bounded inputs, and one `Interaction` whose laws come from a function of its namespace.
- `system-data-and-run-query` lands first. `identify` then reads any data `prepare` takes, an `xarray.Dataset` along
  `sample` and `time` among them, takes the spacing from the `time` coordinate instead of `dt`, and the inputs of an
  identified system are set by drive data of `simulate(horizon, data)` instead of a schedule.
- `add-conditional-transfer-and-discrete-sindy` adds the setting `discrete` of `'sindy'` with `pysindy.DiscreteSINDy`,
  and modifies the requirement "Surrogates are systems". This change does not touch either.
- `add-learning-foundation` is a prerequisite. Observed runs are the data of systems along `sample`, with irregular
  times, missing values, conditions bound with the role start, and inputs bound with the role drive. No class is added
  for them. The package `skcomplex.core.data`, approved on 2026-11-10 and created by that change, holds `observe`,
  which reads trajectories, lists of trajectories, and the data of systems as observed runs, never the results of
  experiments, and `split_runs`. Its decision of 2026-12-07 merges every fit into one function, `identify(data, *,
  system=None, method='sindy', method_params=None, ...)`, with the methods `'gradient'` and `'derivatives'` beside
  `'sindy'`, `'dmd'`, and `'reservoir'`, and the frozen `IdentificationResult` for every method.
- Particle trajectories are read by `_read_particle_snapshots` in `core/analysis/_base.py`. An `Interaction` with the
  binding `among=group, within=Neighborhood('radius', {'radius': r})` states laws for every pair within a cutoff, and
  the reduction `hyperedges(expression, size=k, neighborhood=Neighborhood('radius', {'radius': r}))` sums an expression
  over every set of `k - 1` current neighbours.
- `embedding(source, *, kind='delay', kind_params=None, ...)` of `core/analysis/_embedding.py` has the kinds
  `'delay'` and `'false-nearest-neighbors'`, with their settings in `KINDS`, and returns a frozen `EmbeddingResult`.

## Goals / Non-Goals

**Goals:**
- Every new option of a method of `identify` is a setting of `method_params`, listed with its default in
  `METHOD_PARAMS`, and every new output is a value of `fitted` of the `IdentificationResult`, with a runnable `system`.
- The method `'cluster_expansion'` follows the method of 2611.08314 for the interaction terms, in two and three
  dimensions.
- No value class is added for a setting. A variant is a string option or a setting of a method, and a group of values
  is a plain list, tuple, or dict that its owner checks.

**Non-Goals:**
- Sparse identification of maps, which `add-conditional-transfer-and-discrete-sindy` adds as `discrete=True`.
  Combining it with the weak form, ensembles, parametric libraries, or inputs is left to a later change.
- Implicit SINDy, SINDy for PDEs, and constrained or stability-promoting optimizers. They can be added as more settings
  later.
- Neural lifts of the Koopman operator. They need torch through pykoopman, which is not allowed.
- The self term of dACE for the agent's own past motion, the vertical frame under gravity, and the staged fit. The
  interaction terms are fitted alone. A later change can add the self term on the residual.
- Free-form symbolic regression with PySR, which needs Julia. The learned-term setting recovers terms within a library,
  as Rackauckas et al. do with SINDy.
- Deep variants of VAMP (VAMPnets), which need torch through deeptime's extra.

## Decisions

### Sparse identification

- **Settings, not methods.** Each option changes the library or the optimizer of the same sparse regression, so it is
  a setting of `'sindy'` and not a new method. `METHOD_PARAMS['sindy']` gains `weak=False`, `subdomains=100`,
  `test_degree=4`, `ensemble=None`, `drop_terms=None`, `parameters=()`, `parameter_degree=1`, `inputs=None`, and
  `learned=None`. `get_method_params` already rejects a setting the method does not take, naming `identify`, the
  method, and the setting, and the new checks raise `ValidationError` naming the setting.
- **Weak form.** `weak=True` replaces the polynomial library with `pysindy.WeakPDELibrary` over the same
  `PolynomialLibrary`, on the time grid of every run, with `K` subdomains and test functions of degree `p` as the
  settings `subdomains` and `test_degree`. The coefficients are still those of the polynomial terms, so
  `_get_sparse_laws` builds the same rate laws. The scores are computed in the strong form, on finite differences, so
  they compare across settings.
- **Ensemble.** `ensemble=n` wraps `STLSQ` in `pysindy.EnsembleOptimizer` with `bagging=True`, or with
  `library_ensemble=True` when `drop_terms` is set, seeded from the `random_state` of `identify`. The value `inclusion` of `fitted`
  is the share of `coef_list` that is nonzero per term, NaN without an ensemble. The median coefficients are the ones
  the laws use.
- **Parametric library.** `parameters` names conditions of the observed runs, variables of the data that vary along
  `sample` and not along `time`, and turns into `pysindy.ParameterizedLibrary` with the polynomial library of the
  states and a polynomial library of the parameters of degree `parameter_degree`. PySINDy takes the condition values
  as a control input `u` held constant over each run. Every parameter is a value of the surrogate element that no law
  changes, so it is a parameter of the system, listed by `get_params` as `<label>__rho` and changed with `set_params`
  before `prepare`, and the laws read it as a symbol. Feature names become products such as `rho x`. The value
  `parameters` of `fitted` lists their names.
- **Control inputs.** `inputs` names variables that are control inputs, as the setting of the same name of `'dmd'`
  does, and the variables bound with the role drive in observed runs are inputs as they are. They are split off the
  states and passed as `u` to `SINDy.fit`. The laws read the inputs as values of the surrogate element whose allowed
  values are the bounds of the observed inputs, through the input declarations of `_identify_modes`, which become a
  private helper shared by both methods in `_identify.py`, and drive data of `simulate` set them. The value `inputs` of `fitted`
  lists their names.
- **Runs of many parameter values.** Decided by `add-learning-foundation` on 2026-12-07: `sweep` and `ensemble` return
  dicts of scores and keep no trajectory, so runs come from trajectories. The runs of many parameter values are the
  trajectories of prepared clones, `[clone(system).set_params(rho=r).prepare().simulate() for r in values]`, read by
  `observe` with the set values as conditions. No branch for experiment results is added to `identify`, and a dict of
  scores given as data raises `ValidationError` that names `observe`.
- **Breaking values.** `features` name the terms of the chosen library, which may not be monomials, such as `rho x` or
  the weak terms. `fitted` gains `inclusion`, `parameters`, and `inputs`. The fit errors stay `scores` on the samples
  held out by `validation`, with `training_error` and `validation_error`, so no separate error value is added.
- **Learned terms as equations.** `identify(data, system=hybrid, method='sindy', method_params={'learned': None})`
  reads a system whose laws call `learned_function`, such as the identified `UniversalLotkaVolterraSystem` of the
  foundation. `learned` names the weight parameters of the models to recover, as `get_params` names them, or `None`
  for all. The states of the data give the inputs at which every trained model is evaluated, on the inputs its law
  passes, and the outputs are the targets of one sparse regression per output over the polynomial library of those
  inputs, with the optimizer and settings above. The values `features` and `coefficients` of `fitted` are those of the recovered
  terms. Laws are values that interactions state, so no law is changed in place: the result's `system` is a clone of
  `system` in which every interaction whose laws call a recovered model is wrapped by a private interaction of
  `_identify.py`. When it is prepared, the wrapper prepares the wrapped interaction and replaces every recovered call
  of `learned_function` in its `laws_` by the found expression, so `prepare` and `simulate` run the symbolic model and
  the user's system is unchanged. This is the second step of the universal differential equations of Rackauckas et
  al. (2001.04385), who recover the interaction terms of Lotka-Volterra from a trained network with SINDy. A system
  without learned functions raises `ValidationError` naming `learned_function`. If the foundation keeps `system` off
  `identify(method='sindy')`, `system` becomes a setting of `method_params` instead, with the same checks.

### Slow coordinates

- `embedding(kind='tica')` and `embedding(kind='vamp')` read series by the existing path and fit
  `deeptime.decomposition.TICA` or `VAMP` with the settings `lag`, a number of samples, and `dimension`, the number of
  coordinates kept, in `kind_params`, listed in `KINDS`. They pool the pairs of every run without joining two runs.
  `EmbeddingResult` gains the fields `timescales`, the implied timescales `-lag dt / ln |lambda_i|`, `singular_values`,
  NaN for TICA, and `score`, the VAMP-2 score, and its `points` hold the projected coordinates.
- deeptime 0.5.0, released 2026-11-07, needs numpy, scipy, scikit-learn, and threadpoolctl, ships wheels for Python
  3.10 to 3.14, and is licensed LGPL-3.0. Its previous release, 0.4.5 of 2025-04-09, lacks the wheels of Python 3.14, so
  the lower bound is 0.5.0. It is a runtime dependency, since the core imports it. Its torch extra is not installed.
- Users: molecular dynamics (slow conformational coordinates), climate (slow modes of variability), neuroscience (slow
  features of recordings), and fluids (coherent structures), so the kinds are step 2, options of an analysis of the
  core.

### Mode decomposition

- **Settings.** `METHOD_PARAMS['dmd']` gains `delays=0` and `eigenfunction_tolerance=0.1`, and `dictionary` takes a
  transformer, `None`, or a list of them.
- **Eigenfunctions.** The left eigenvectors come from `scipy.linalg.eig(operator, left=True)`, normalised against the
  modes. `fitted` gains `eigenfunctions` (one column per eigenfunction, one row per observable),
  `eigenfunction_errors` on the held-out pairs, and `valid`, true where the error is below `eigenfunction_tolerance`.
  Evaluating an eigenfunction on new states is `dictionary.transform(states) @ eigenfunctions`, so no callable is
  stored.
- **Readout.** With a dictionary, the readout `C` is fitted by least squares from the lifted training samples to the
  variables and returned as `readout` of `fitted`. Observables are a constructor parameter of a system, so the result's
  `system` is built with `observables`, one `Observable` per variable, `C g`. Its `observables_` then holds them, and
  every `simulate` records them.
- **Delays.** `delays=d` stacks `d` past samples with every sample before lifting, as `pydmd.HankelDMD` does, and fits
  the same exact DMD, so control inputs and dictionaries keep working. The delayed copies are states of their own,
  named `x_lag1` and so on, and not the past values `x[-1]` of a map, since the lifted system evolves them by its
  linear operator. Stacking by hand over HankelDMD keeps one fitting path for every setting.
- **Dictionary choice.** A list of dictionaries runs the fit once per candidate with `sklearn.base.clone` and keeps the
  one of smallest error on the samples held out by `validation`, or on the runs that `split_runs` holds out when the
  data hold several runs. `fitted` gains `dictionary_errors`, one per candidate, and `dictionary` is the kept one. A
  search over hyperparameters, such as the bandwidth of `Nystroem`, is a list of candidates the user builds, so no
  search class is added. A list with `validation=0` raises `ValidationError`.

### Cluster expansion

- **Library survey.** dACE.jl and ACEpotentials.jl are Julia packages, which the project does not call. No Python
  package expands vector laws over pairs of vectors per neighbour. e3nn is torch. So the basis is written in the core
  with NumPy, and the fit uses `sklearn.linear_model.BayesianRidge`, which maximises the evidence as the paper does.
- **A method of `identify`.** Decided on 2026-12-07. A cluster expansion makes a runnable system from runs, which is
  what `identify` does, so it is the method `'cluster_expansion'` of `identify(data, method=..., method_params=...)`,
  as `'neural_operator'` of `add-torch-surrogates` and the particle methods of `add-neural-particle-simulators` are. A
  separate analysis `cluster_expansion` with its own `ClusterExpansionResult` was rejected as a second way of making a
  system from data.
- **Settings.** Keys of `method_params`, checked by `get_method_params`: `group` (required), `cutoff` (required),
  `order=3`, `degrees=None`, and `chiral=False`. `validation` and `random_state` are the keywords of `identify`.
  `degrees` is a dict from body order to total degree. A missing or wrong setting raises `ValidationError` that names
  `method_params` and the key. The code lives in `core/experiments/_cluster_expansion.py`, called by `_identify.py`.
- **Basis in 2D.** Positions and velocities are complex numbers. One-particle functions are `f_c(rho) P_n(y(rho))
  P_l(2|u|^2 - 1) rhat^m_r u^m_u` with the cutoff `f_c(rho) = (1 - rho^2 / R^2)^2`, the transformed distance `y` of the
  paper, and Legendre polynomials from `numpy.polynomial.legendre`. Centre functions are `P_p(2|v|^2 - 1) v^m`. A
  product is kept only if its charges add to 1, which makes it equivariant. Real coefficients make the law also
  equivariant under reflections, which is the default, and `chiral=True` keeps complex coefficients by fitting real and
  imaginary parts as separate columns.
- **Basis in 3D.** The heading frame of the paper: the velocity of the member gives `e3`, perpendicular parts are
  complex, and the same charge rule applies, with the perpendicular and axial accelerations fitted as two outputs. An
  agent at rest keeps the frame of its last nonzero velocity.
- **Pure body orders.** The sum over distinct neighbour tuples is expanded by inclusion and exclusion into products of
  pooled features, as in the paper, so each environment costs one pass over its neighbours per feature. `order` is at
  most 4, which the method needs and which keeps the set partitions small.
- **Degrees.** `degrees` maps each body order to its total polynomial degree, defaulting to those of the paper. The
  smoothness prior `1 + deg^4` scales the columns before the fit, which is the same as a weighted penalty.
- **Data.** Accelerations are finite differences of the recorded velocities, or the recorded rate of the velocity when
  the trajectory holds it. `validation` holds out whole runs with `split_runs` to report the relative force error.
- **System.** The result's `system` is a `System` of the group, an `Element` with `n_members=` members on a
  `ContinuousSpace`, and one interaction per body order, each stating a `RateLaw` on the second derivative of the
  position, `x.diff(t, 2)`. Order 1 is bound to the group alone. Order 2 is bound with `among=group,
  within=Neighborhood('radius', {'radius': cutoff})`, and its law is the fitted 2-body term of a pair. Orders 3 and 4
  sum the fitted term with `hyperedges(..., size=k, neighborhood=Neighborhood('radius', {'radius': cutoff}))`. The laws
  are written as symbolic polynomials of the one-particle features of the tuple, so the compiler shares the features
  between terms. These interactions are private classes of `_cluster_expansion.py`, as `_SurrogateElement` is of
  `_identify.py`.
- **Result.** The `IdentificationResult` of every method: `system`, `scores`, `training_error`, `validation_error`,
  and `fitted`, which holds `coefficients`, `basis` (a tuple of `(body order, degree, label)` per basis function),
  `alpha` and `lambda_` of the ridge, `contributions` (one array per body order), and `predictive_std`. No result
  class is added.

### New system

- `OnlineOfflineActivityNetworkSystem` lives in a new module `_online_offline.py` of `social/spreading`. It is one
  ready-made `OnlineOfflineActivityNetworkSystem(BaseSystem)` with the model parameter `form`, `'stochastic'` or
  `'mean_field'`, whose `_prepare` sets `system_`. The stochastic form is one `Element` with one member per node of a
  `NetworkSpace`, whose value `status: Annotated[str, {'S1', ..., 'S5'}]` holds the five compartments, and one
  `Interaction` bound to the group that states `JumpLaw` channels per member from the counts of its neighbours, read by
  reductions over `Neighborhood('adjacency')`, on a complete graph when `network=None`. The mean-field form is one
  `Element` of the five fractions and one interaction that states the `RateLaw` terms of equation (1) of the paper. Its
  tuned horizon is the private class attribute `_horizon`, as `system-data-and-run-query` asks. Primitives: `jumps`,
  `discrete-states`, `networks`, `groups`, `interactions`, `rates`.

## Risks / Trade-offs

- [The weak library of PySINDy changes its arguments between releases] → The wrapper passes only `function_library`,
  `spatiotemporal_grid`, `K`, and `p`, which are stable since 1.7, and a test pins the Lorenz result.
- [Symbolic laws of a 4-body expansion with many terms compile slowly] → Laws are polynomials of shared features, the
  default degrees are moderate, and the inventory probe uses `order=3` for the free run.
- [The cluster expansion is new code in the core] → It is checked against exact equivariance, permutation invariance,
  and pure body orders on random environments before any fit.
- [Bird swarm has no cutoff] → The probe takes a cutoff larger than the swarm, so every pair is a neighbour.
- [`add-conditional-transfer-and-discrete-sindy` edits the same function] → Its edits are one setting and one branch
  of `_identify_sparse`, so the second change to land rebases on the first with no change of design.

### Placement

| Component | Placement step | Where | Domains that use it |
| --- | --- | --- | --- |
| New settings of `identify(method='sindy')` and `identify(method='dmd')` | 2, options of an experiment that reads series by their tags | `core/experiments/_identify.py` | physics, chemistry, ecology, epidemiology, social spreading, engineering |
| `learned` of `identify(method='sindy')` | 2, an option of an experiment that reads series and systems by their tags | `core/experiments/_identify.py` | ecology and epidemiology (unknown rates of hybrid models), pharmacology (covariate maps), physics and chemistry (closures), engineering (grey box models) |
| `'tica'` and `'vamp'` of `embedding` | 2, kinds of an analysis that reads series by their tags | `core/analysis/_embedding.py` | molecular dynamics, climate, neuroscience, fluids |
| The method `'cluster_expansion'` of `identify` | 2, a method of the one experiment that makes a system from data, reading particle and agent trajectories | `core/experiments/_cluster_expansion.py`, called by `_identify.py` | collective behaviour in biology, active matter in physics, crowds in social systems, swarms of robots in engineering |
| `OnlineOfflineActivityNetworkSystem` | 3, one system | `social/spreading/_online_offline.py` | social |

## Open Questions

- Is a private wrapper interaction that replaces recovered calls of `learned_function` in the `laws_` of the wrapped
  interaction the right way to return the symbolic model, or should `learned_function` of `add-learning-foundation`
  take a replacement expression of its own? The answer depends on how that change places the learned model in a law.
- Settled on 2026-12-07: `identify` takes `system` as a keyword, as `add-learning-foundation` decided, and
  `_identify.py` and `_cluster_expansion.py` share their private helpers inside `core/experiments`.
