## Why

`skcomplex.core.engine` holds about 72,700 lines in 193 modules: `compile` 32,900, `problems` 15,400, `solvers` 11,200, `viz` 4,500, `backends` 3,800, `runtime` 2,300 and `translators` 1,700. Users never see most of it, but every contributor pays for it, and it slows every change. The compile passes, problem records, kernels and solver contract grew one model at a time, so some paths are duplicated or serve a single system.

## What Changes

- Measure the engine: callers of every private class and function, dead code by vulture plus a caller search, and duplicated logic between passes, problems and solvers.
- Remove dead code, and fold helpers with one caller into it.
- Merge passes and problem records that do the same work for different forms.
- Move code that serves one field or one system out of the engine into that field's `common` package or the system module, as the placement rule says.
- Keep behaviour and the public API unchanged, and prove it with the existing tests.
- Record the size before and after, by package.

## Capabilities

### Modified Capabilities

- `package-layout`: the engine holds no dead code or single-caller helpers, one path does each piece of work, field-specific code leaves the engine, and the shrinking keeps behaviour and the public API unchanged.

## Impact

`src/skcomplex/core/engine` and the field packages that receive moved code. No public API changes. Package moves and splits need the user's approval first.
