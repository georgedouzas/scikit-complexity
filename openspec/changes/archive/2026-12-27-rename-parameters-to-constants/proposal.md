## Why

The library uses "parameter" for two things. A parameter is a value that no law changes, such as the mass of a ball,
and `System.parameters_` lists them. `get_params` returns the parameters of an estimator in the scikit-learn sense,
which also holds the start values of states, the solver, and every other argument. A reader of the README cannot tell
which one a sentence means, and the constitution forbids a name that collides with a concept of a dependency. This
change keeps "params" for what `get_params` returns, as scikit-learn does, and calls a value that no law changes a
constant.

## What Changes

- The values of a system split into states, which a law changes, and constants, which no law changes. Every name,
  docstring, message, page, and gallery script that means the second kind says constant.
- **BREAKING** `System.parameters_` becomes `System.constants_`.
- **BREAKING** `Interaction(params=...)` becomes `Interaction(constants=...)`, and the deep `get_params` of an
  interaction lists `constants` and each of its entries.
- **BREAKING** `VariableKind.PARAMETER` (`'parameter'`) becomes `VariableKind.CONSTANT` (`'constant'`), and the kind of
  a declaration, of a data variable, and of a binding follows.
- **BREAKING** `ParameterError` and `ParameterShapeError` become `ParamError` and `ConstantShapeError`, with the
  finding codes `param` and `constant-shape`, and the finding code `parameter-bounds` becomes `constant-bounds`.
- **BREAKING** The engine names follow: `parameters` and `initial_parameters` of the problems become `constants` and
  `initial_constants`, `adaptive_parameters` becomes `adaptive_constants`, `parameter_symbols` becomes
  `constant_symbols`, `get_member_parameters` becomes `get_member_constants`, the `parameters` of `CompiledElement`,
  `Frame`, and `TrajectoryResult` become `constants`, and the `parameters_` of a running simulation and of a solver
  become `constants_`.
- **BREAKING** `SystemView.parameters`, `get_parameter`, and `set_parameter` become `constants`, `get_constant`, and
  `set_constant`, in `SystemViewProtocol` too.
- **BREAKING** `RerunObserver(parameters=...)` becomes `RerunObserver(constants=...)`, and `InvariantsResult.parameters`
  becomes `constants`. `FitLawResult.parameters` stays, since it holds the parameters of a SciPy distribution.
- **BREAKING** The key `parameters` of the `kind_params` of `stability` and `lyapunov` becomes `constants`, and the
  logged entities of `RerunObserver` move from `parameters/` to `constants/`.
- **BREAKING** The arguments that name `get_params` entries take the scikit-learn word: `sweep(parameters=...)` becomes
  `sweep(params=...)`, and `orbit_diagram(parameter=...)` becomes `orbit_diagram(param=...)`.
- Names that keep the scikit-learn sense stay: `get_params`, `set_params`, and every `*_params` argument, such as
  `solver_params`, `kind_params`, and `update_params`. So do the hyperparameters of an optimizer and the parameters of
  a `scipy.stats` distribution in `draw`.
- The README and the user guide define the terms once: a value is a property of an element or an interaction, a state
  is a value that a law changes, a constant is a value that no law changes, and the params of a system are what
  `get_params` returns, the start values of its states, its constants, and its other arguments.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `system-modeling`: states and constants follow from the laws, `constants_`, the `constants` of an interaction, and
  the requirements that place and read constants.
- `base-interfaces`: the ready-made systems hold model constants, and the settings of a component are its params.
- `system-data`: free names reach interactions as constants do, drive data of constants, and `ParamError`.
- `model-compilation`: states and constants are addressed by path, and constants stay symbolic until run time.
- `declared-state-elements`: a declared element accepts its states and constants as data.
- `experiments`: the experiments sweep params, and calibrate, rank, and identify constants.
- `learning-dynamics`: learning trains the constants of a nested system, and matrix-valued constants.
- `rerun-visualization`: constants are visible, `RerunObserver(constants=...)`, and the default blueprint.
- `agent-based-modeling`, `analysis-interface`, `anomalous-processes`, `capability-tags`, `co-simulation`,
  `complex-states`, `constraint-based-models`, `control`, `core-extensibility`, `data-driven-dynamics`,
  `external-backends`, `general-mechanisms`, `hybrid-dynamics`, `law-kinds`, `model-gallery`, `nonlocal-operators`,
  `ode-jacobians`, `pde-solvers`, `phase-space-fields`, `simulation`, `stochastic-maps`, `symbolic-analysis`,
  `system-dynamics-import`, `tensor-fields`, `trajectory-analysis`, and `user-documentation`: their requirements say
  constant for a value that no law changes, and params for what `get_params` returns.

## Impact

- `src/skcomplex`: about 190 files, every package. The rename is semantic, so each use is read and classed by its
  sense before it changes.
- `tests`, `docs/examples` (the gallery), `docs/overview` (the user guide), `README.md`, and `CONTRIBUTING.md`.
- The main specs of the modified capabilities, through the deltas of this change.
- The changelog: one breaking commit for the enums and errors, and one for the names of every other package, with a
  trailer for each renamed public name.
- The active changes whose artifacts say parameter in the constant sense take the new word when they are posted again.
