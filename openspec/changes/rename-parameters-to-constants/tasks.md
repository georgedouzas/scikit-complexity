# Tasks

Group 1 is one breaking commit, and groups 2 to 7 are one more, since their names cross packages. Each commit has
changelog trailers that map every renamed public name to its new one. Each
use of "parameter" is classed by its sense as the design says before it changes, and after each group a search for
`parameter` in the packages it touched lists only the scikit-learn, signature, and other-library senses.

## 1. Enums and errors

- [x] 1.1 Rename `VariableKind.PARAMETER` (`'parameter'`) to `VariableKind.CONSTANT` (`'constant'`), and
  `ParameterError` and `ParameterShapeError` to `ParamError` and `ConstantShapeError` with the finding codes `param`
  and `constant-shape`, and the finding code `parameter-bounds` to `constant-bounds`, with their docstrings, the
  troubleshooting page, and their uses in the gallery, and verify the doctests of `enums` and `errors` and
  `tests/test_errors.py` pass

## 2. Components

- [x] 2.1 Rename the declaration kind `'parameter'` to `'constant'` and its private class, with every reader in
  `components`, and rename `SystemViewProtocol.parameters`, `get_parameter`, and `set_parameter` to `constants`,
  `get_constant`, and `set_constant`, and verify `pytest tests/components` passes
- [x] 2.2 Rename `Interaction(params=...)` to `Interaction(constants=...)`, so the deep `get_params` lists `constants`
  and each of its entries, rename the private helpers of `BaseInteraction` that read constants, and verify the
  scenarios "One-off interactions read their constants by name" and "Systems expose the params of their parts by
  nested names" through `pytest tests/components/interactions`
- [x] 2.3 Reword the docstrings and messages of `components` by sense, and verify the doctests of `components` and
  the conventions check on `src/skcomplex/components` pass

## 3. Engine

- [x] 3.1 Rename the problem names: `parameters` and `initial_parameters` to `constants` and `initial_constants`,
  `adaptive_parameters`, `parameter_symbols`, and `get_member_parameters` to `adaptive_constants`,
  `constant_symbols`, and `get_member_constants`, and the `parameters` of `CompiledElement`, `Frame`, and
  `LearningProblem` to `constants`, keeping `hyperparameters`, and verify `pytest tests/engine/problems
  tests/engine/compile` passes
- [x] 3.2 Rename the `parameters_` of the simulations and solvers to `constants_`, `TrajectoryResult.parameters` to
  `constants`, `SystemView.parameters`, `get_parameter`, and `set_parameter` to `constants`, `get_constant`, and
  `set_constant`, and `RerunObserver(parameters=...)` to `RerunObserver(constants=...)`, and verify the scenarios of
  `rerun-visualization` and `pytest tests/engine` pass
- [x] 3.3 Reword the docstrings and messages of `engine` by sense, and verify the doctests of `engine` and the
  conventions check on `src/skcomplex/engine` pass

## 4. Systems

- [x] 4.1 Rename `System.parameters_` and `BaseSystem.parameters_` to `constants_`, and the kind `'parameter'` of a
  data variable and of a binding to `'constant'`, reword the docstrings by sense, and verify the scenarios "States
  and constants follow from the laws" and "Free names reach interactions as constants do" through
  `pytest tests/systems` and the doctests of `systems`

## 5. Analysis and experiments

- [x] 5.1 Rename `InvariantsResult.parameters` to `constants`, keep `FitLawResult.parameters` of SciPy, follow the
  declaration kind in the automata analysis, reword the docstrings by sense, and verify `pytest tests/analysis` and
  the doctests of `analysis` pass
- [x] 5.2 Rename `sweep(parameters=...)` to `sweep(params=...)` and `orbit_diagram(parameter=...)` to
  `orbit_diagram(param=...)`, follow the declaration kind in `replicate`, reword the docstrings by sense, and verify
  `pytest tests/experiments` and the doctests of `experiments` pass

## 6. Gallery

- [ ] 6.1 Rename the names of groups 1 to 5 in `docs/examples`, say "model constant" where a script says "model
  parameter", keep the physics terms such as "order parameter", and verify the scripts that read a renamed attribute
  or pass `constants=` to a class of their own with
  `cd docs && ../.venv/bin/python -m gallery_tools run --all --no-capture <system>`, leaving the full gallery to CI

## 7. User guide and README

- [ ] 7.1 Reword the user guide by sense, with the vocabulary of the design on the pages of elements and interactions,
  update `docs/generate_components.py` for the renamed names, and verify `nox -s docs -- build` passes with no
  warning
- [x] 7.2 Rewrite the Overview of `README.md` with the vocabulary: a value is a property of an element or an
  interaction, a state is a value that a law changes, a constant is a value that no law changes, and `get_params`
  returns the params, then show `constants_` and `get_params` in its code, reword the rest of the README and
  `CONTRIBUTING.md` by sense, and verify `pytest README.md CONTRIBUTING.md` passes

## 8. Active changes and checks

- [ ] 8.1 Reword the artifacts of the active changes that say parameter in the constant sense, and verify
  `openspec validate --all --strict` passes
- [ ] 8.2 Verify `nox -s fast-3.14`, the conventions check on `src`, ruff, black, and mypy pass, and that a search for
  `parameters_`, `VariableKind.PARAMETER`, and the keyword `params` of an interaction finds no use in `src`, `tests`,
  and `docs`

## Workflow follow-up

- Post this change as an issue with `openspec/scripts/change_issues.py`, and post the reworded active changes again.
- Archive the change, commit, and close its issue.
