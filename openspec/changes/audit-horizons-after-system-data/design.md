## Context

Before #143 a gallery call read `simulate(until=300, dt=0.05)`, or `simulate(until=300)` with the system's own step.
After it the first became `simulate(horizon=300)` in many places, at the default spacing of 0.5 for 300 time units.

## Decisions

- **History decides.** The call before #143 says which spacing the example was written for. A script compares the two
  versions of each call and lists the examples that lost a `dt`.
- **Explicit grids where it matters.** An example that lost a `dt` passes `np.arange(n + 1) * dt`, as the guide shows.
- **One helper in tests.** Grids of the form `np.arange(n) * dt` that end at `until` use `_horizon(until, dt)`. Grids
  that serve another purpose, such as uneven frames, stay as they are.
