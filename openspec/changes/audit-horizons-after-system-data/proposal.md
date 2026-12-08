## Why

Change #143 replaced `until` and `dt` with one `horizon` argument. A bare number, such as `simulate(horizon=300)`, runs
to that time at the default spacing, the smallest of 0.01, 0.02, 0.05, and so on that keeps the run at most 1000 frames
long. The rewrite of the call sites dropped `dt` in many places, and 16 tests failed for it until they were fixed by
hand. Two kinds of call sites were left unchecked:

- The gallery holds 339 calls with a bare horizon in 255 examples. Where an example used a `dt` before #143, its frames
  now lie at the default spacing instead, which changes the frames its recording, its plots, and its stated numbers
  rely on, without any check failing.
- The tests spell 572 horizons by hand as `np.arange(n) * dt`, although `tests/conftest.py` already holds the helper
  `_horizon(until, dt)` that builds the grid from the end time and the step.

## What Changes

- Compare each gallery call with its form before #143, at commit `a08feab7a`. Where the example set `dt`, restore that
  spacing with an explicit grid, and where it did not, keep the bare horizon.
- Replace the hand-written grids of the tests with the shared helper, where the grid is a plain run to an end time at a
  step.
- Add a convention check that a gallery call with a bare horizon runs a system whose tuned spacing it does not
  override silently, or that it states its grid.

## Capabilities

### Modified Capabilities

- `model-gallery`: each example runs at the spacing its text and figures assume.
- `test-suite`: the tests build a run to an end time at a step with one shared helper.

## Impact

Up to 255 gallery examples, the test modules that build grids by hand, and `openspec/scripts/check_conventions.py`. No
library code changes.
