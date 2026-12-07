## Context

`CharbonneauTrafficSystem` in `src/skcomplex/systems/engineering/traffic/_drivers.py` builds one group `cars`
(`MotoristElement` with the states `x`, `v`, `rank`) and two interactions run by the Mesa solver:

- `SafeDistanceInteraction` sets an `UpdateLaw` per car, `_adjust`, which finds the car ahead and the car behind by
  scanning `system.get_agents(self.target)` with `next(...)`. That is `O(N)` per car and `O(N^2)` per step.
- `CarelessBrakingInteraction` sets one system `UpdateLaw`, `_drive`, which sorts the cars by rank, then with one
  draw `random() < probability` brakes one car drawn with `integers(len(cars))`, then moves every car by its speed,
  capped at `gap` behind the car ahead. It reads the hard-coded group `'cars'` and the parameter `braking` of the
  system, while it stores a `braking` of its own.

The measurements of proposal.md (9.994 against about 8.6 expected, quadratic cost) follow from these two points.
`DelayedFollowingInteraction.T` is annotated `RealSet.open(0, oo)`, so the domain check rejects `T = 0`.

## Goals / Non-Goals

**Goals:**
- Per-driver Bernoulli braking as the default, with the former rule kept as an explicit mode.
- One sort and vectorised arithmetic per step, so long roads run in seconds.
- `T = 0` accepted by the delayed car following system.

**Non-Goals:**
- A compiled (Numba) map of the road. The agent form stays, since the visual of `CharbonneauTrafficSystem` logs the
  cars as agents (`rerun-visualization`, "Traffic on a road").
- Changing the deterministic speed rule (brake by 3 under the safe distance, accelerate by 1 otherwise).

## Decisions

- **`mode` on `CarelessBrakingInteraction`.** `mode: Annotated[str, FiniteEnumeratedSet(['driver', 'single'])] =
  'driver'`. Under `'driver'` the law draws `system.random_state.random(N) < probability` and brakes the cars of the
  mask; under `'single'` it keeps the former draw. The alternative, a second interaction class for the former rule,
  would duplicate the motion code. The system does not expose `mode`, since Charbonneau's model is per driver; a user
  who wants the former rule builds the interaction, or sets `braking__mode` with `set_params` (open question below).
- **One pass per step.** The speed rule and the random braking run in the single system law of the road, on arrays:
  the cars are sorted by `rank` once, `gaps = np.diff(x)` gives the distance to the car ahead, the lead car takes
  its distance to the car behind as now, speeds take `-braking` or `+acceleration` and are clipped to
  `[0, speed_limit]`, the mask brakes, and the positions move with `np.minimum(x + v, x_ahead - gap)`. The values are
  written back to the views once. `SafeDistanceInteraction` keeps its parameters (`safe_distance`, `braking`,
  `acceleration`, `speed_limit`), which the road law reads as `adjust.<name>` with `system.get_parameter`, so no value
  lives twice. Its per-car law is removed, since running it per car is the quadratic part; its docstring states that
  the road law applies it.
  Alternative considered: keep the per-car law and cache the ranks in `system.storage` per step, as
  `RelocationInteraction` caches kinds. It removes the scan but keeps `N` Python calls with view overhead per step, and
  splits one rule over two laws whose order matters.
- **Role, not name.** The road law reads `system.get_agents('cars')` through the role of the interaction and its own
  `braking`, the speed lost when braking at random, as the docstring already says.
- **`T` in `[0, oo)`.** `DelayedFollowingInteraction.T` becomes `RealSet.closed_open(0, oo)`. With `T = 0` the law
  `(leader - follower)(t=t - 0)` simplifies to the undelayed expression, so the problem compiles as an ODE. A test
  checks that the compiled form is an ODE and that the chain converges to the small-delay chain.
- **Placement.** All of it is step 3, recipes of one field in `systems/engineering/traffic`. No core change.

## Risks / Trade-offs

- [Seeded results change] → The change is marked breaking in proposal.md; the gallery example and the tests that read
  speeds are rerun and their thresholds set from the new rule.
- [Ordering of the rule changes subtly] → The former run order was speed rule per car, then braking, then motion; the
  single law keeps exactly this order, and a test with `probability=0` checks the deterministic part against a
  hand-computed three-car road.
- [Charbonneau's own listing] → If the book's code brakes one random car per step, `'single'` reproduces it. See
  Open Questions.

## Migration Plan

Users who relied on the former rule build `CarelessBrakingInteraction(..., mode='single')`. Nothing else changes in
the API.

## Open Questions

- Whether `CharbonneauTrafficSystem` should also expose `mode` as a model parameter. It changes only the signature of
  the system, not the rule or the tasks, and defaults to per driver either way.
