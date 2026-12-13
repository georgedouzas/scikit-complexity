## Why

The docstring of `HypercyclesSystem` describes the long-time behaviour of large cyclic hypercycles in a way that holds
only for `alpha > 0` (#138). It says that from five molecules "some members die out and the others settle at a fixed
point". With `alpha = 0`, the equal replication rates of the classical elementary hypercycle of Eigen and Schuster,
the interior fixed point is unstable from five members on, but no member dies out: all of them oscillate on a stable
periodic orbit.

The issue's snippet, rewritten for the current API (`HypercyclesSystem(molecules=5, alpha=alpha, omega=1.0,
until=3000).prepare().simulate(initial_state={'soup.x': x0})`, with `x0 = 0.2` for every member, `+0.02` on the first
and `-0.02` on the second), still reproduces on the current code. The minimum and maximum of every member over the
second half of the run are:

- `alpha = 0.0`: every member keeps oscillating between `0.0014` and `0.783`; none dies out.
- `alpha = 0.1`: the members settle at `[0.3, 0.2, 0.1, 0.0, 0.4]`, so one member dies out and the others settle at
  a fixed point, as the docstring says.
- `alpha = 0.01` with six members, the gallery's setting, run until 20000: every member still returns to above `0.84`
  over the last tenth, so a small difference in the rates keeps the oscillation.

With equal rates the interior fixed point `x_i = 1 / n` is a saddle from `n = 5` on: the largest eigenvalue of its
Jacobian on the simplex has real part `omega cos(2 pi / n) / n > 0`, and the hypercycle oscillates with all members
present on a stable limit cycle. With rates that differ (`alpha > 0`), some members can die out and the rest settle at
a fixed point. The docstring must distinguish the two cases.

## What Changes

- The docstring of `HypercyclesSystem` states the behaviour of the `'cycle'` topology for both cases: up to four
  members the interior fixed point is stable; from five members, with `alpha = 0` the interior fixed point is a saddle
  whose leading eigenvalue has real part `omega cos(2 pi / n) / n` and all members oscillate on a stable limit cycle,
  and with `alpha > 0` the cycle can break, so that some members die out and the others settle at a fixed point, as
  for five members with `alpha = 0.1`, while six with `alpha = 0.01` keep oscillating.
- A test pins both cases, so the documented behaviour cannot drift again.
- The gallery example of hypercycles names the oscillating case where it describes large cycles.
- No behaviour of the system changes.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds a requirement on the documented long-time behaviour of cyclic hypercycles of five or more
  members, with equal and with unequal growth rates.

## Impact

- Code: the docstring of `HypercyclesSystem` in `src/skcomplex/systems/biology/evolution/_prebiotic.py`. No logic
  changes.
- Tests: `tests/systems/biology/evolution/test_prebiotic.py`.
- Docs: `docs/examples/biology/evolution/plot_hypercycles.py`, if its text repeats the claim.
- No new dependencies. Not breaking.
