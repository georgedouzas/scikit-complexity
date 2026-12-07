## Why

Issue #114: `CharbonneauTrafficSystem` brakes one random driver per step, not each driver with probability `p`, and
it is slow. The issue reports:

```python
tr = simulate(CharbonneauTrafficSystem(100, probability=0.1, random_state=1), until=3000, random_state=1)
np.mean([tr.get_agents('cars', f).values['v'].mean() for f in range(2000, 3001)])  # 9.994
```

With each driver braking with probability `p`, a single isolated car averages about 9.25, and Charbonneau's crowded
road about 8.6. The system appears to brake only one random driver per step. It is also slow: 300 cars by 5000 steps
take about 300 s. A minor point: `DelayedCarFollowingSystem` rejects `T = 0`, since its domain is `(0, oo)`, and
allowing `T = 0` would cover the undelayed model.

Still reproduces on the current code (2026-12-07, after `simplify-user-specs`), with the current API
`CharbonneauTrafficSystem(n_cars=100, probability=0.1, random_state=1).prepare().simulate(until=3000)`:

- 100 cars, mean speed over frames 2000 to 3000: **9.994**, in 14.6 s.
- One car, the same window: 9.145, since with one car "one random driver" and "every driver" coincide.
- 300 cars by 300 steps: 10.3 s, so 5000 steps take minutes, and the cost per step grows with the square of the
  number of cars.
- `DelayedCarFollowingSystem(n_cars=3, T=0.0).prepare()` raises `ValidationError: follow_1.T = 0.0 is not in its
  domain (0, +oo).`

The code confirms the cause. `CarelessBrakingInteraction._drive` draws one number per step and, below `probability`,
brakes one car drawn at random, so the expected number of braking drivers per step is `p`, not `p N`. The speed rule
`SafeDistanceInteraction._adjust` scans the whole group to find the car ahead of every car, which is quadratic.

## What Changes

- **BREAKING (results)**: every step each driver of `CharbonneauTrafficSystem` brakes by `braking` independently with
  the probability `probability`, so a crowded road jams as in Charbonneau (2017). Runs with a seed give other
  trajectories than before.
- `CarelessBrakingInteraction` gains `mode`, `'driver'` (the default, each driver with the probability) or
  `'single'` (the former rule, one random driver with the probability), so the former behaviour stays reachable.
- The speed rule, the random braking, and the motion of the cars run as one pass over the cars sorted once per step,
  in NumPy, so a step costs `O(N log N)` and 300 cars by 5000 steps run in well under a minute.
- `CarelessBrakingInteraction` reads its group through its role `cars` and its braking through its own parameter,
  not the hard-coded group name `'cars'`.
- `DelayedFollowingInteraction` and `DelayedCarFollowingSystem` accept the reaction time `T = 0`, the undelayed
  Gazis-Herman-Rothery model, whose problem is an ODE.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds requirements for the per-driver random braking and the speed of Charbonneau's traffic system,
  and for the undelayed limit of the delayed car following system.

## Impact

- Code: `src/skcomplex/systems/engineering/traffic/_drivers.py` (`SafeDistanceInteraction`,
  `CarelessBrakingInteraction`, `CharbonneauTrafficSystem`) and
  `src/skcomplex/systems/engineering/traffic/_car_following.py` (domain of `T`).
- Tests: `tests/systems/engineering/traffic/test_drivers.py` and
  `tests/systems/engineering/traffic/test_car_following.py`.
- Docs: `docs/examples/engineering/traffic/plot_charbonneau_traffic.py` and the docstrings of the touched classes.
- No new dependencies. Seeded results of `CharbonneauTrafficSystem` change.
