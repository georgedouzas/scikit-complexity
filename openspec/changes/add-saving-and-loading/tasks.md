## 1. Descriptions of systems

- [ ] 1.1 Add `SerializationError(SkcomplexError)` to `src/skcomplex/errors.py` with its docstring and export, add
  `save` to `VERBS` in `openspec/scripts/check_conventions.py`, and verify `tests/test_errors.py` and the
  convention checks pass
- [ ] 1.2 Add `src/skcomplex/systems/_description.py` with the private functions that describe a value as a JSON
  node and load it back, for scalars, complex numbers, lists, tuples, dicts, NumPy arrays and scalars, estimators,
  frozen dataclasses, enums, named functions and classes, and partials, and the resolution of the shortest re-exporting
  import path, and list the module in the import contract of the system modules in `pyproject.toml`, verified by
  `nox -s checks`
- [ ] 1.3 Raise `SerializationError` at describing for a lambda, a local function, a `Generator`, a Sage expression, and
  any other value, with the path of the parameter, and verify the lambda-law and generator scenarios with tests in
  `tests/systems/test_description.py`
- [ ] 1.4 Raise `SerializationError` at loading for a path that does not import, a path of the wrong kind, and a
  parameter the class does not take, and verify the unknown-class, unknown-parameter, and `os:system` scenarios with
  tests

## 2. System files

- [ ] 2.1 Add `save_system` and `load_system` in `src/skcomplex/systems/_storage.py`, which write and read the
  format name, `format_version` 1, `library_version`, and the system, check the format version and the root class, and
  call `_check` of the loaded system, re-export both from `skcomplex.systems` with doctests, list the module in the
  import contract, and verify the doctests run
- [ ] 2.2 Add tests in `tests/systems/test_storage.py` for the system-of-a-module, class-of-a-script, readable-file,
  prepared, nested-system, partial-observable, newer-format, invalid-setting, and older-library-version scenarios
- [ ] 2.3 Save and load the system in `check_system` of `docs/examples/shared/checks.py` and compare the parameters of
  both, and verify the gallery run passes
- [ ] 2.4 Add tests that define the systems in their module and rerun `LotkaVolterraSystem()` and
  `OrnsteinUhlenbeckSystem(random_state=3)` after loading and compare their states with the runs of the saved systems

## 3. Data files

- [ ] 3.1 Add `save_data` and `load_data` in `src/skcomplex/systems/_storage.py`, which write NetCDF 3 through the
  `scipy` engine with the attributes `skcomplex_format_version` and `skcomplex_system`, re-export both with doctests,
  and verify the doctests run
- [ ] 3.2 Encode complex variables as real and imaginary parts and `int64` and `uint64` variables as two 32-bit words
  along `<name>_part` with `skcomplex_dtype`, decode them in `load_data`, and verify the complex-and-64-bit scenario
  with a test
- [ ] 3.3 Read the system of a data file in `load_system` and raise `SerializationError` for a file without one, and
  verify the run, run-and-its-system, values-of-a-group, and data-without-a-system scenarios with tests
- [ ] 3.4 Verify with a test in `tests/experiments/test_calibration.py` that `calibrate` reads a loaded trajectory
  as it reads `trajectory.to_dataset()`

## 4. Experiment files

- [ ] 4.1 Add `save_experiment` and `load_experiment` in `src/skcomplex/experiments/_storage.py`, which store every
  entry but `params` along `run` through `save_data`, rebuild `params` from the `param_<name>` entries, and raise
  `SerializationError` for an entry of object dtype, re-export both from `skcomplex.experiments` with doctests, and
  verify the doctests run
- [ ] 4.2 Add tests in `tests/experiments/test_storage.py` for the sweep-with-seeds, scores-that-are-arrays,
  ragged-scores, and rerun-of-an-experiment scenarios

## 5. Documentation

- [ ] 5.1 Add a section on saving and loading to `docs/overview/user_guide/simulate.md` after the section on the
  trajectory, covering `save_system`, `load_system`, `save_data`, `load_data`, the values a description holds, rerunning
  a saved run, and the statement that a file runs the imports it names and must come from a trusted source, and verify
  its Python blocks run in the test session
- [ ] 5.2 Add a subsection on saving experiment tables to `docs/overview/user_guide/run_experiments.md`, and verify its
  Python blocks run
- [ ] 5.3 Add a section to `docs/examples/biology/ecology/plot_lotka_volterra.py` that saves the system and its run,
  loads them, and plots the rerun over the saved run, and verify the gallery run passes
- [ ] 5.4 Commit the functions as conventional `feat` commits, and verify `nox -s changelog` lists them

## 6. Verification

- [ ] 6.1 Run `nox -s checks`, the tests of the touched modules, and the strict docs build, and fix every finding
