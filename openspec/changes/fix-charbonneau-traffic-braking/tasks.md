## 1. Per-driver random braking

- [ ] 1.1 Add a failing test in `tests/systems/engineering/traffic/test_drivers.py` that runs
  `CharbonneauTrafficSystem(n_cars=100, probability=0.1, random_state=1)` until 3000 and asserts the mean speed over
  frames 2000 to 3000 is below 9.5, and verify it fails on the current code (9.994)
- [ ] 1.2 Add `mode: Annotated[str, FiniteEnumeratedSet(['driver', 'single'])] = 'driver'` to
  `CarelessBrakingInteraction` in `src/skcomplex/systems/engineering/traffic/_drivers.py`, brake every car of the mask
  `random(N) < probability` under `'driver'` and keep the former single draw under `'single'`, read the group through
  the role `cars` and the braking through the interaction's own `braking`, and verify the tests of 1.1 pass
- [ ] 1.3 Add tests for the scenarios "No braking without probability", "Former rule on request" (mean speed above
  9.9 under `'single'`), and "Braking events per step" (mean within 2 of 20 for 200 cars), and verify they pass
- [ ] 1.4 Update the docstrings of `CarelessBrakingInteraction` and `CharbonneauTrafficSystem` to say that each driver
  brakes with the probability, and verify the doctests of the module pass

## 2. One pass per step

- [ ] 2.1 Move the speed rule of `SafeDistanceInteraction` into the road law of `CarelessBrakingInteraction` as array
  arithmetic over the cars sorted once by rank, reading `adjust.safe_distance`, `adjust.braking`,
  `adjust.acceleration`, and `adjust.speed_limit` with `system.get_parameter`, remove the per-car law, and verify
  `test_charbonneau_cars_keep_order_and_distance` and a hand-computed three-car test with `probability=0` pass
- [ ] 2.2 Add a test that `CharbonneauTrafficSystem(n_cars=300, random_state=0)` runs until 5000 in under 60 s with
  the cars in order and at least the gap 1 apart, marked slow if the suite marks long runs, and verify it passes
- [ ] 2.3 Check that the visual of the system still logs `cars/x` as a time series, and verify the traffic scenario
  of `tests/core/engine/viz/test_rerun.py` passes

## 3. Undelayed car following

- [ ] 3.1 Change the domain of `T` of `DelayedFollowingInteraction` in
  `src/skcomplex/systems/engineering/traffic/_car_following.py` to `RealSet.closed_open(0, oo)` and the docstrings of
  the interaction and of `DelayedCarFollowingSystem` to say `T = 0` is the undelayed model, and verify with tests in
  `tests/systems/engineering/traffic/test_car_following.py` the scenarios "Zero reaction time" (an ODE problem that
  matches the chain with `T = 1e-3` within 1e-2) and "Negative reaction time"

## 4. Docs and checks

- [ ] 4.1 Rerun `docs/examples/engineering/traffic/plot_charbonneau_traffic.py`, update its text to the per-driver
  rule and the new mean speed, and verify the gallery check passes
- [ ] 4.2 Commit the fix as a conventional `fix` commit that names the breaking change of seeded results, and verify
  `nox -s changelog` lists it
- [ ] 4.3 Run `nox -s checks`, the tests of `tests/systems/engineering/traffic`, and the strict docs build, and fix
  every finding
