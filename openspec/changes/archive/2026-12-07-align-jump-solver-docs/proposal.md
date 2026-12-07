## Why

Closes #145. The strict docs build fails on three examples of the component pages, found while checking #131. Two expect
`RungeKuttaSolver(method='euler')` to reject a jump reaction with a `TagError`, and one expects the message to name
"laws rate". Neither holds any more:

- Since commit `423e2bd25` (2026-11-20) an ODE solver runs a jump law as its mean, by design: `JumpLaw(k * a, {a: -1})`
  becomes `RateLaw(a, -k * a)`. The `simulation` spec states it ("the second as its mean"), but the `capability-tags`
  spec still has the scenario "an ODE solver on a system whose tags hold the law kind `jump` raises an error".
- The solver check names the law form, as in "does not fit the law forms rate", not "laws rate".

The library behaves as intended. The capability-tags spec and the three examples are stale.

## What Changes

- Replace the stale scenario of the `capability-tags` requirement "Functions read tags" with one where the solver truly
  does not fit: `GillespieSolver` on a system of rate laws, rejected when preparing. Add a scenario that an ODE solver
  runs a jump law as its mean.
- Rewrite the examples of `docs/generate_components.py`:
  - The interactions page shows `GillespieSolver` rejecting a rate reaction.
  - The laws page shows an Euler run of a jump law reaching its mean, then `GillespieSolver` rejecting a rate law.
  - The systems page asserts the current message, "law forms rate".

## Capabilities

### Modified Capabilities

- `capability-tags`: the requirement "Functions read tags" gets scenarios that match the mean of jumps under an ODE
  solver.

## Impact

`openspec/specs/capability-tags/spec.md` and `docs/generate_components.py`. No code and no API changes.
