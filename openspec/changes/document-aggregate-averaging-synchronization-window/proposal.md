## Why

The docstring of `AggregateAveragingSynchronizationSystem` states the synchronisation window of two coupled logistic
maps incompletely (#137). It says that without delay the synchronized orbit "is stable for `kappa > (r - 1) / (2 r)`,
which is `3 / 8`" at `r = 4`, and that the maps synchronize when `|r (1 - 2 kappa)| < 1` for `T = 0`.

- That criterion has an upper end as well: `|r (1 - 2 kappa)| < 1` means `(r - 1) / (2 r) < kappa < (r + 1) / (2 r)`,
  that is `3/8 < kappa < 5/8` at `r = 4`. "Stable for `kappa > 3/8`" is wrong for `kappa > 5/8`.
- `|r (1 - 2 kappa)| < 1` bounds `|f'(a)|` by its maximum `r`, so it is a sufficient condition (uniform contraction
  transverse to the diagonal), not the sharp one. The sharp condition for typical orbits uses the transverse Lyapunov
  exponent `lambda_perp = lambda + ln|1 - 2 kappa|`. At `r = 4`, `lambda = ln 2`, so the synchronized chaotic orbit
  attracts typical states for `1/4 < kappa < 3/4`.

The issue asks that the docstring give the window with both ends, state which condition is sufficient
(`(r - 1)/(2 r) < kappa < (r + 1)/(2 r)`) and which is sharp for typical orbits (`|1 - 2 kappa| < e^{-lambda}`, that is
`1/4 < kappa < 3/4` at `r = 4`), and say the same for the delayed case.

The issue's reproduction, rewritten for the current API (`AggregateAveragingSynchronizationSystem(x1=x1, x2=x2,
kappa=kappa, until=2000).prepare().simulate()`, 20 random initial conditions per coupling drawn from
`default_rng(0)` in `[0.05, 0.95]`, synchronized when the last 200 differences stay below `1e-6`), still gives on the
current code `0.2 0`, `0.3 20`, `0.7 20`, `0.8 0`: the window at `r = 4` contains `0.3` and `0.7`, outside
`(3/8, 5/8)`, in line with `1/4 < kappa < 3/4`. The docstring is unchanged since 0.9.0. The gallery example
`plot_aggregate_averaging_synchronization.py` already shades `1/4 < kappa < 3/4`, so the docstring contradicts it.

For the delayed case, the Bernoulli shift has the constant slope `r`, so its root condition on
`z^(T + 1) - r (1 - kappa) z^T + r kappa` is exact, both sufficient and sharp. The delayed logistic coupling has no
closed-form window. A probe on the current code at `r = 4`, with the first 10 of the seeded initial conditions above
per coupling from `0.05` to `0.95` in steps of `0.05`, until 2000, synchronized 5 of 10 at `kappa = 0.5` and 3 of 10 at
`kappa = 0.55` for `T = 1`, no run at any other coupling, and no run at all for `T = 2`. The same reproduction at
`kappa = 0.24` and `0.76` gives 0 of 20 and at `0.26` and `0.74` gives 20 of 20, so the sharp ends hold to `0.01`.

## What Changes

- The docstring of `AggregateAveragingSynchronizationSystem` gives the window without delay with both ends: the
  sufficient condition `(r - 1) / (2 r) < kappa < (r + 1) / (2 r)`, `3/8 < kappa < 5/8` at `r = 4`, of uniform
  contraction, and the sharp condition for typical orbits `|1 - 2 kappa| < e^{-lambda}` with the Lyapunov exponent
  `lambda` of the map, `1/4 < kappa < 3/4` at `r = 4`.
- For the delay, it states that the root condition of the Bernoulli shift is exact because its slope is constant, and
  that the window of the delayed logistic coupling has no closed form and follows from the transverse Lyapunov exponent
  of the delayed linearization, which at `r = 4` synchronizes only some initial states near `kappa = 1 / 2` for `T = 1` and none for `T = 2`.
- Tests pin both ends of the sharp window at `r = 4` without delay.
- No behaviour of the system changes.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds a requirement on the documented synchronization window of aggregate averaging, sufficient and
  sharp, without and with delay.

## Impact

- Code: the docstring of `AggregateAveragingSynchronizationSystem` in
  `src/skcomplex/systems/physics/synchronization/_chaos.py`. No logic changes.
- Tests: `tests/systems/physics/synchronization/test_chaos.py`.
- Docs: `docs/examples/physics/synchronization/plot_aggregate_averaging_synchronization.py` is already correct and only
  gets a sentence naming the sufficient window, if it helps the reader.
- No new dependencies. Not breaking.
