## Context

`AggregateAveragingSynchronizationSystem` in `src/skcomplex/systems/physics/synchronization/_chaos.py` couples two maps
by `x_i(t + 1) = f(a_i)` with `a_1 = (1 - kappa) x_1(t) + kappa x_2(t - T)` and the mirror for `a_2`, for the
logistic map `f(a) = r a (1 - a)` or the Bernoulli shift `f(a) = r a mod 1`. Its docstring gives the lower end of the
logistic window only, and gives the uniform-contraction criterion as if it were the window (see proposal.md - Why).
The gallery example already uses the sharp window `1/4 < kappa < 3/4`.

## Goals / Non-Goals

**Goals:**
- A docstring that names both ends of the window, which condition is sufficient, which is sharp for typical orbits,
  and what holds with a delay.
- Tests on both sides of both ends of the sharp window at `r = 4`.

**Non-Goals:**
- Computing the delayed logistic window in closed form, or adding an analysis of the transverse Lyapunov exponent.
- Changing the dynamics, the defaults, or the Bernoulli windows the docstring already lists.

## Decisions

- **Docstring wording without delay.** "Without delay, a difference `d` of the maps follows `d(t + 1) = f'(x(t)) (1 -
  2 kappa) d(t)` to first order. Since `|f'| <= r`, the synchronized orbit contracts uniformly for `|r (1 - 2 kappa)| <
  1`, that is `(r - 1) / (2 r) < kappa < (r + 1) / (2 r)`, `3 / 8 < kappa < 5 / 8` for `r = 4`, a sufficient
  condition. Typical orbits synchronize when the transverse Lyapunov exponent `lambda + ln |1 - 2 kappa|` is negative,
  with the Lyapunov exponent `lambda` of the map, so for `|1 - 2 kappa| < e^(-lambda)`, which is `1 / 4 < kappa < 3 / 4`
  for `r = 4`, where `lambda = ln 2`. The maps agree in one step for `kappa = 1 / 2`."
- **Docstring wording with delay.** For the Bernoulli shift the existing root condition stays and is called exact,
  because the constant slope makes the linear transverse map the true one, so its sufficient and sharp conditions
  coincide; for `T = 0` it reduces to `|r (1 - 2 kappa)| < 1`, which equals `|1 - 2 kappa| < e^(-lambda)` with
  `lambda = ln r`. For the logistic map with a delay, the window follows from the largest Lyapunov exponent of
  `d(t + 1) = f'(x(t)) ((1 - kappa) d(t) - kappa d(t - T))` along the synchronized orbit, which has no closed form; at
  `r = 4` a delay leaves at most couplings near `1 / 2` that synchronize some initial states.
- **Tests by simulation.** A parametrized test runs 20 initial conditions from a fixed seed at `kappa` in `0.2, 0.3,
  0.7, 0.8` with `until=2000`, as the issue's comment does, and asserts all synchronize at `0.3` and `0.7` and none at
  `0.2` and `0.8`. Alternative considered: a test of the docstring text, rejected as brittle.

## Risks / Trade-offs

- [Near the ends of the sharp window synchronization is intermittent (on-off intermittency, riddled basins)] → The
  test couplings sit `0.05` inside and outside the ends, where the issue's reproduction gives 20 of 20 and 0 of 20.
- [The test of 80 runs of 2000 steps is slow] → One prepared system is reused with `simulate(initial_state=...)` and
  `set_params(kappa=...)`, so it compiles once per coupling at most.

## Migration Plan

None. Documentation and tests only.
