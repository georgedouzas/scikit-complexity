## 1. Descriptions of systems

- [ ] 1.1 Add `SerializationError(SkcomplexError)` to `src/skcomplex/core/errors.py` with its docstring and export, add
  `save` to `VERBS` in `openspec/scripts/check_conventions.py`, and verify `tests/core/test_errors.py` and the
  convention checks pass
- [ ] 1.2 Add `src/skcomplex/core/systems/_description.py` with the private functions that describe a value as a JSON
  node and load it back, for scalars, complex numbers, lists, tuples, dicts, NumPy arrays and scalars, estimators,
  frozen dataclasses, enums, named functions and classes, and partials, and the resolution of the shortest re-exporting
  import path, and list the module in the import contract of the system modules in `pyproject.toml`, verified by
  `nox -s checks`
- [ ] 1.3 Raise `SerializationError` at describing for a lambda, a local function, a `Generator`, a Sage expression, and
  any other value, with the path of the parameter, and verify the lambda-law and generator scenarios with tests in
  `tests/core/systems/test_description.py`
- [ ] 1.4 Raise `SerializationError` at loading for a path that does not import, a path of the wrong kind, and a
  parameter the class does not take, and verify the unknown-class, unknown-parameter, and `os:system` scenarios with
  tests

## 2. System files

- [ ] 2.1 Add `save_system` and `load_system` in `src/skcomplex/core/systems/_storage.py`, which write and read the
  format name, `format_version` 1, `library_version`, and the system, check the format version and the root class, and
  call `_check` of the loaded system, re-export both from `skcomplex.core.systems` with doctests, list the module in the
  import contract, and verify the doctests run
- [ ] 2.2 Add tests in `tests/core/systems/test_storage.py` for the ready-made, readable-file, prepared,
  nested-system, partial-observable, newer-format, invalid-setting, and older-library-version scenarios
- [ ] 2.3 Add a test that saves and loads every system of `all_systems()` with its defaults and compares the parameters
  of both, and verify it passes
- [ ] 2.4 Add tests that rerun `LotkaVolterraSystem()` and `OrnsteinUhlenbeckSystem(random_state=3)` after loading and
  compare their states with the runs of the saved systems

## 3. Data files

- [ ] 3.1 Add `save_data` and `load_data` in `src/skcomplex/core/systems/_storage.py`, which write NetCDF 3 through the
  `scipy` engine with the attributes `skcomplex_format_version` and `skcomplex_system`, re-export both with doctests,
  and verify the doctests run
- [ ] 3.2 Encode complex variables as real and imaginary parts and `int64` and `uint64` variables as two 32-bit words
  along `<name>_part` with `skcomplex_dtype`, decode them in `load_data`, and verify the complex-and-64-bit scenario
  with a test
- [ ] 3.3 Read the system of a data file in `load_system` and raise `SerializationError` for a file without one, and
  verify the run, run-and-its-system, values-of-a-group, and data-without-a-system scenarios with tests
- [ ] 3.4 Verify with a test in `tests/core/experiments/test_calibration.py` that `calibrate` reads a loaded trajectory
  as it reads `trajectory.to_dataset()`

## 4. Experiment files

- [ ] 4.1 Add `save_experiment` and `load_experiment` in `src/skcomplex/core/experiments/_storage.py`, which store every
  entry but `params` along `run` through `save_data`, rebuild `params` from the `param_<name>` entries, and raise
  `SerializationError` for an entry of object dtype, re-export both from `skcomplex.core.experiments` with doctests, and
  verify the doctests run
- [ ] 4.2 Add tests in `tests/core/experiments/test_storage.py` for the sweep-with-seeds, scores-that-are-arrays,
  ragged-scores, and rerun-of-an-experiment scenarios

## 5. Documentation

- [ ] 5.1 Add a section on saving and loading to `docs/overview/user_guide/simulate.md` after the section on the
  trajectory, covering `save_system`, `load_system`, `save_data`, `load_data`, the values a description holds, rerunning
  a saved run, and the statement that a file runs the imports it names and must come from a trusted source, and verify
  its Python blocks run in the test session
- [ ] 5.2 Add a subsection on saving experiment tables to `docs/overview/user_guide/run_experiments.md`, and verify its
  Python blocks run
- [ ] 5.3 Add a section to `docs/examples/biology/ecology/plot_lotka_volterra.py` that saves the system and its run,
  loads them, and plots the rerun over the saved run, since the gallery holds one example per ready-made system and
  `check_coverage` reports any other file as an orphan, and verify the gallery check passes
- [ ] 5.4 Commit the functions as conventional `feat` commits, and verify `nox -s changelog` lists them

## 6. Verification

- [ ] 6.1 Run `nox -s checks`, the tests of the touched modules, and the strict docs build, and fix every finding
