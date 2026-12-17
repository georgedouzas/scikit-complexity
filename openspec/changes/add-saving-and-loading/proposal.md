## Why

A system and its runs live only in the Python session that made them. An unprepared system pickles, as the requirement
`Observables pickle` asks, but a pickle ties the file to the classes and the versions of one environment and runs
code when it loads. A prepared system and a `TrajectoryResult` do not pickle at all: both hold compiled code, such as
the local functions of `BaseBackend` and `LawKernel`, and the lazy imports of Sage. A user who calibrates a model, runs
a long ensemble, or wants to send a run to a colleague has no way to keep the system and its results on disk and to
reproduce the run later. The library already speaks the two structures that saving needs: every system is a
scikit-learn estimator with `get_params`, and every run converts to an `xarray.Dataset` with `to_dataset()`.

## What Changes

- New functions `save_system(system, path)` and `load_system(path)` in `skcomplex.core.systems`. A system is saved as a
  JSON description: the import path of its class and its parameters, read with `get_params(deep=False)`, with every
  nested estimator, such as a solver, an element, an interaction, a space, or a nested system, described the same way.
  The file records a format version and the version of the library. Loading imports the classes, checks every
  parameter name against the class, builds the system, and checks its settings as `prepare` does first. The loaded
  system is unprepared and has the parameters of the saved one.
- A description holds numbers, strings, `None`, lists, tuples, dicts, NumPy arrays, estimators, frozen dataclasses such
  as `Observable`, enums, module-level functions and classes, and `functools.partial` objects of them. A value it
  cannot hold, such as a lambda, a local function, a NumPy `Generator` as `random_state`, or a Sage expression, raises
  the new `SerializationError` at saving, which names the path of the parameter and tells the user what to pass
  instead.
- New functions `save_data(data, path, system=None)` and `load_data(path)` in `skcomplex.core.systems`. `save_data`
  writes any data that `as_dataset` takes, a `TrajectoryResult` included, to a NetCDF 3 file, with the description of
  the system in its attributes. `load_data` returns the `xarray.Dataset`, which `prepare`, `simulate`, and the
  experiments take as data. `load_system` also reads the system of such a file, so a saved run can be rerun.
- New functions `save_experiment(result, path, system=None)` and `load_experiment(path)` in
  `skcomplex.core.experiments`, for the dict results of `sweep`, `ensemble`, and `compare_scenarios`, stored as a NetCDF
  file with one entry per run along the dimension `run`.
- New error `SerializationError` in `skcomplex.core.errors`.

## Capabilities

### New Capabilities

- `persistence`: saving systems as portable descriptions, saving data and runs with the system that made them, saving
  the tables of experiments, and loading all of them back with named errors.

### Modified Capabilities

None.

## Impact

- Code: new modules `src/skcomplex/core/systems/_description.py` and `src/skcomplex/core/systems/_storage.py`, a new
  module `src/skcomplex/core/experiments/_storage.py`, a new error in `src/skcomplex/core/errors.py`, and the
  re-exports of both packages. The import contract of the system modules in `pyproject.toml` lists the new modules.
- No new dependencies. The standard library writes JSON, and `xarray` writes NetCDF 3 through the `scipy` engine, both
  runtime dependencies already.
- Docs: a section on saving and loading in `docs/overview/user_guide/simulate.md`, a subsection in
  `docs/overview/user_guide/run_experiments.md`, and a section of the gallery example of `LotkaVolterraSystem`.
- Not breaking. Pickling keeps its current behaviour.
