## Context

Every configurable class derives from `_BaseEstimator` in `src/skcomplex/base.py`, a child of
`sklearn.base.BaseEstimator`, so `get_params(deep=False)` returns the constructor arguments, stored unmodified, and
`__sklearn_clone__` rebuilds an unprepared object from them. `System` takes its `elements`, `interactions`, `systems`,
and `space` as constructor arguments, and `BaseSystem` takes the model parameters and the settings `random_state`,
`observables`, `invariants`, `bindings`, `learning`, `learning_params`, `solver`, `solver_params`, `backend`, and
`backend_params`. The parameters of the systems of the gallery, built with their defaults, hold
only `None`, numbers, complex numbers, strings, booleans, tuples, dicts, solver estimators, `Neighborhood` components,
frozen `Observable` dataclasses whose callables are module-level functions or `functools.partial` objects of them, and
one module-level function, `temperature` of `HeatLShapeSystem`. All of them pickle unprepared.

A prepared system does not pickle: `pickle` fails on the local function `evaluate` of
`BaseBackend._get_adding_function`, and `cloudpickle` on a `LazyImport` of Sage. A `TrajectoryResult` holds its compiled
`problem` and fails the same way. `TrajectoryResult.to_dataset()` returns the recorded states, parameters, reporters,
and observables as an `xarray.Dataset` over `time`, with `member` or the space axes, and leaves out agent states whose
members change and values that are no numbers. `as_dataset` of `systems/_data.py` turns a dict, a DataFrame, a
Dataset, or a trajectory into a Dataset, and `prepare`, `simulate`, and the experiments read their data through it.
`sweep`, `ensemble`, and `compare_scenarios` return the dict of `_run_rows` in `experiments/_runs.py`: `params`,
`param_<name>`, `scenario`, `replicate`, `random_state` as `uint64`, and `score_<name>`, one entry per run.

The installed `xarray` 2026.9.0 lists the engines `scipy`, `h5netcdf`, and `store`. `h5netcdf` arrives only through
PyDMD and is not declared. The `scipy` engine writes the 64-bit offset variant of NetCDF 3, which rejects
`complex128`, casts `int64` to `int32` only when the values fit, and keeps dotted names, names with `/`, strings, and
booleans.

## Goals / Non-Goals

**Goals:**
- A system file that a later version of the library, another machine, or a reader of the JSON can load or read.
- A run file that tools outside the library read, and that names the system that made it.
- Loading that fails with a named error for an unknown class, an unknown parameter, or an unknown format.

**Non-Goals:**
- Saving prepared state, such as `system_`, `initial_state_`, compiled kernels, or the caches of Numba and JAX.
  `prepare` derives them again.
- Saving the data of `prepare`. The user saves it with `save_data` next to the system.
- Describing values that are no data, such as lambdas, local functions, Sage expressions, NumPy generators, NetworkX
  graphs, and Shapely geometries. Such a system can still pickle while it is unprepared.
- Saving the agents snapshots, events, structures, and recorded draws of a trajectory, which `to_dataset()` leaves out,
  and loading a file back into a `TrajectoryResult`, which needs a compiled problem.
- Saving the frozen results of `calibrate`, `sensitivity`, `basin_stability`, and the other experiments that return a
  `Result`. A calibrated system is saved with `save_system(result.system, path)`.
- Zarr and HDF5 files. The loaded Dataset converts with `to_zarr` or `to_netcdf` of `xarray`.
- A change to pickling. Unprepared systems keep pickling and prepared ones keep failing.

## Decisions

- **Functions, not methods.** The verbs of a family are fixed, `prepare` and `apply`, and a system adds only
  `simulate`. Saving is a function of a system, as `as_dataset` is a function of data, so `save_system`, `load_system`,
  `save_data`, and `load_data` live in `skcomplex.systems`, and `save_experiment` and `load_experiment` in
  `skcomplex.experiments`, which build on the systems. The verbs `save` and `load` name what the functions do,
  `load` is already in the vocabulary of `check_conventions.py`, and `save` joins it with this change. The names avoid
  `load_dataset`, which is a function of `xarray`.
- **A description of parameters, not a pickle.** The description is what `clone` reads, the class and
  `get_params(deep=False)`, so it holds the settings that define a system and nothing it derives. It is JSON, which the
  standard library writes and any reader opens. A node is a JSON scalar, a JSON list for a list, or an object with the
  key `kind`: `tuple`, `dict` with a list of key and value pairs so keys keep their type, `complex`, `array` with
  `dtype`, `shape`, and `values`, `scalar` for a NumPy scalar, `estimator` with `class` and `params`, `value` with
  `class` and the init fields of a frozen dataclass, `enum` with `class` and `name`, `name` for a module-level function
  or class, and `partial` with `function`, `args`, and `keywords`. The file holds `format`, `format_version` 1,
  `library_version` from `importlib.metadata.version('scikit-complexity')`, and `system`.
- **Import paths.** A class or a function is stored as `module:qualname`, with the shortest package that re-exports it
  when there is one, such as `skcomplex.systems:System`, so renaming a private module does not break saved files. The
  systems of the gallery are copied, not imported, so a class of a script is stored under `__main__`, which loads only
  where that script or notebook defines it. The error at loading then asks for a class of an importable module, and the
  user guide says so. A path is accepted at saving only when importing it gives the same object back, which rejects
  lambdas, local functions, and classes defined inside functions.
- **Values that cannot be described raise at saving.** The error names the path of the parameter in the system, such as
  `interactions[0].laws` or `observables[1].expression`, and its type, and tells the user to pass a module-level
  function, an integer seed, or plain numbers, or to pickle the unprepared system. A Sage expression is no exception to
  this rule: its text form does not parse back for derivatives, as `diff(f(t), t, t)` showed, and a pickle inside the
  JSON would make loading run code.
- **Loading checks before it builds.** `load_system` reads the format and raises `SerializationError` for another
  `format` or a `format_version` above the one it knows. It resolves every path, and raises for a module or a name that
  does not exist, and for an `estimator` path that is no `BaseEstimator` subclass, a `value` path that is no frozen
  dataclass, or an `enum` path that is no `Enum`. It compares the names of `params` with `_get_param_names()` of the
  class and raises for a name the class does not take. It builds the system and calls its `_check`, so a bad value
  raises the `ValidationError` that `prepare` would. The library version is kept for the reader and is not compared,
  since a file of an older version loads whenever its classes and parameters still exist. Loading imports the modules
  that the file names and calls the constructors of estimators and dataclasses, which only store their arguments, so the
  user guide says once that a file runs the imports it names and should come from a trusted source.
- **NetCDF 3 through the `scipy` engine.** SciPy is a runtime dependency, so the default install writes and reads the
  files. `h5netcdf` and `netCDF4` would need a declared dependency for compression and 64-bit integers, which runs of
  this size do not need. Zarr would have to be an optional extra, and the core may not use one. `save_data` calls
  `as_dataset(data)`, encodes the variables that NetCDF 3 lacks, and writes the file with the attributes
  `skcomplex_format_version` and, with a system, `skcomplex_system`, the JSON description as text. `load_data` opens the
  file with `xarray.open_dataset(path, engine='scipy')`, loads it into memory, closes it, and decodes the variables.
- **Encoding of the missing types.** A complex variable is stored as its real and imaginary parts along a trailing
  dimension `<name>_part`, and a variable of `int64` or `uint64` as its high and low 32-bit words along the same
  dimension, both with the attribute `skcomplex_dtype` naming the original type, which `load_data` restores exactly.
  The dimension is named after the variable so two encoded variables do not share it. This keeps the seeds of the
  experiments, which are `uint64`, and the states of quantum systems, which are complex.
- **A run is reproduced from its system.** `load_system` takes a data file too and reads `skcomplex_system`, so
  `load_system(path).prepare().simulate(horizon=dataset['time'].values[1:])` repeats a run whose system has an integer
  `random_state`, as two runs of one seeded system are equal today. A run of `random_state=None` loads, but its draws
  differ, which the user guide states. A data file without a system raises `SerializationError` in `load_system`.
- **Experiment tables along `run`.** `save_experiment` turns every entry but `params` into a variable over `run`, with
  the extra dimensions `<name>_dim_<i>` for scores that are arrays of one shape, as `to_dataset` names extra dimensions.
  `params` is not stored, since `load_experiment` rebuilds it from the `param_<name>` columns. An entry of object dtype,
  which `_stack` builds for values of different shapes or for rows that lack a name, raises `SerializationError` that
  names the entry. The file goes through `save_data`, so it carries the system and the same encodings.
- **Libraries surveyed.** `pickle`, `joblib`, and `cloudpickle` keep instances, not descriptions, and fail on prepared
  systems and trajectories, as tried above. `skops.io` persists scikit-learn estimators safely, but it stores the state
  of the instance, the prepared attributes included, and would be a new dependency. `hydra-core` builds objects from a
  `_target_` path and keywords, the pattern this change follows, but it reads YAML configurations through OmegaConf and
  would bring two dependencies for a few dozen lines. `xarray` already writes NetCDF, so the core holds only the
  description of systems and the encoding of the missing types.

- **Placement.** The functions are step 2, numerics that every system needs, in `skcomplex.systems` and
  `skcomplex.experiments`. They read systems through the estimator contract alone and never name a class of
  `skcomplex.systems`.

## Risks / Trade-offs

- [A default changes between versions] → The description stores every parameter, defaults included, so a loaded system
  keeps the values it was saved with.
- [A parameter is renamed or removed] → Loading raises `SerializationError` with the class and the parameter, and the
  user edits the JSON, which is readable.
- [Large arrays in JSON] → Arrays such as adjacency matrices are written as nested lists, which is slow above a few
  million entries. Systems of the gallery draw such arrays from `random_state` in `_prepare`, so their parameters stay
  small.
- [NetCDF 3 has no compression] → Files of long runs of large groups are large. The user converts the loaded Dataset
  with `to_netcdf` of `xarray` and a NetCDF 4 engine when it is installed.

## Migration Plan

None. The functions are new, and nothing that exists changes.

## Open Questions

None.
