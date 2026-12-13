## Context

Change #81 (`simplify-user-specs`) already merged `compile/passes` into `compile`, folded the solver variants into `method` options and made engine records private. This change goes further, inside the engine only.

## Decisions

- No package moves, splits or new packages without the user's approval.
- Behaviour is unchanged, so no test changes except tests of removed private code.

## Measurement

Measured on 2026-12-13 over `src/skcomplex/core/engine`, 74,763 lines in 194 modules: 34,789 lines of code, 28,096
of docstrings, 11,501 blank, and 377 of comments.

| Package | Modules | Lines |
| --- | --- | --- |
| `compile` | 66 | 33,354 |
| `problems` | 51 | 15,635 |
| `solvers` | 30 | 12,057 |
| `viz` | 17 | 4,738 |
| `backends` | 10 | 3,810 |
| `runtime` | 11 | 2,465 |
| `translators` | 5 | 1,813 |
| top level | 4 | 891 |

- Names without a caller: vulture over `src` and a reference count of every engine definition find one,
  `FiniteVolumeKernel.closed_form`.
- Reach: every one of the 726 systems was prepared and run for ten frames under coverage with one context per
  system, and the default suite under `tests/core`, `tests/systems/physics`, `tests/systems/general` and
  `tests/systems/chemistry` ran under coverage too. 73 functions, 898 lines, run in neither. Some are hooks of base
  classes and protocols, and the rest are branches no system or test takes.
- Duplicates: pylint finds three copied blocks of 8 lines or more, in the numba and numpy backends, the gradient
  flow and Metropolis solvers, and the Runge-Kutta and SDE solvers.
- Single callers: 982 definitions have one caller, 427 of them 15 lines or shorter.
- Fields: 27 modules are reached by systems of one field only. All but the operator path (operator lowering,
  kernel, problem, compiler, the Hilbert space error and the expectation visual, about 2,400 lines) are general
  methods, such as Metropolis, symplectic and Strang splitting steps or linear programs, that one field uses today.
- Docstrings: the 1,692 private functions carry 12,797 lines of docstring body beyond their summary, which the
  constitution does not allow for a private function.

## Plan

Approved by the user on 2026-12-13:

- A: cut the docstring of every private function of the engine to its summary, about 12,800 lines.
- B: remove the functions no system and no test reaches, after a caller search, about 700 lines.
- C: fold helpers of 15 lines or less into their only caller where the caller stays within the size rules, about
  1,500 lines.
- D: merge the three copied blocks, about 60 lines.
- The operator path stays in the engine: operator dynamics on a Hilbert space is cross-domain in principle, and moving
  it would need a way for fields to extend the engine, which is a package change of its own.

## Result

| Package | Modules | Lines before | Lines after |
| --- | --- | --- | --- |
| `compile` | 66 | 33,354 | 27,236 |
| `problems` | 51 | 15,635 | 13,655 |
| `solvers` | 30 | 12,057 | 10,136 |
| `viz` | 17 | 4,738 | 3,920 |
| `backends` | 10 | 3,810 | 3,115 |
| `runtime` | 11 | 2,465 | 2,172 |
| `translators` | 5 | 1,813 | 1,668 |
| top level | 4 | 891 | 869 |
| total | 194 | 74,763 | 62,771 |

- A: 1,692 private docstrings cut to their summary, 11,635 lines. Abstract hooks and their overrides keep the whole
  docstring.
- B: every function that no system and no test reached has a caller. It runs at import, in a slow test, or in a branch
  that one model takes, so removing it would change behaviour. Only `FiniteVolumeKernel.closed_form`, read by tests
  alone, went.
- C: 71 of 524 single-caller helpers folded, about 360 lines. The rest are callbacks or dispatch entries, return early,
  run inside a comprehension, are called from another module, or name a step of a long caller.
- D: the backends share their law forms and noise kinds. The other two copied blocks are the tags each solver declares
  and one call to the shared fixed-step loop, which stay.
- No module moved, and every `__all__` of the engine is unchanged.

The engine tests, the catalog tests, and the engine docstring examples passed: 2,972 passed, 2,151 skipped, in 3.5
minutes on 6 workers. The run with `--slow` is left to the continuous integration.
