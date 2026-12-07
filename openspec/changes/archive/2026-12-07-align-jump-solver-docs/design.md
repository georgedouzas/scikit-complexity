## Context

`PassCompiler` turns a jump law into the rate laws of its mean when the solver's form is ordinary differential
equations (`_get_mean_jumps` in `src/skcomplex/core/engine/compile/_census.py`). So the census of a jump reaction under
`RungeKuttaSolver(method='euler')` holds the law form `rate`, and the solver check passes. A solver that does not fit
the law forms is still rejected while preparing, as `GillespieSolver` on rate laws shows.

## Decisions

- **Keep the mean of jumps.** It is specified in `simulation` and tested in `general-mechanisms`. Only the stale
  scenario of `capability-tags` changes.
- **Show a real incompatibility.** `GillespieSolver` on a rate law is the clearest case of a solver that does not fit:
  it draws events and has no rate to integrate.
- **Assert the message as it is.** The examples check "law forms rate", the words of `check_compatible`.

## Risks / Trade-offs

- None for users: no code changes.
