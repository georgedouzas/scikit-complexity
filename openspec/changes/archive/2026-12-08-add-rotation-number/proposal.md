## Why

Issue #110: there is no analysis for the mean rotation frequency (winding number) of an oscillator or a phase
variable. `[n for n in dir(skcomplex.core.analysis) if any(k in n.lower() for k in ('wind','rotat','freq'))]` returns
`[]`. The Synchronization chapter unwraps the angle in the `(x, ẋ)` plane and fits its slope, for Arnold tongues and
the devil's staircase. The issue requests `rotation_number(trajectory, variable or (x, v))`, returning the mean
frequency and the winding number of maps and flows.

### State on the current code (2026-12-07, after `simplify-user-specs`)

It still reproduces. The same list comprehension returns `[]`. The nearest names are the kind `'mean-rotation'` of
`alignment`, which measures how a group of agents turns about its centre, and the private `_windings` of
`_defects.py`, which counts the winding of a field around each plaquette. Neither gives the mean frequency of a phase
over time. The phase states of the systems already declare their period, for example `oscillators.theta` of
`KuramotoSystem` has the period `2π` in its entry, while `CircleMapSystem` wraps `map.theta` with an explicit
`mod(..., 1)` and declares no period.

## What Changes

- New analysis `rotation_number(source, *, kind='phase', kind_params=None, variables=None)` in
  `skcomplex.core.analysis`, returning `RotationNumberResult`.
- The kind `'phase'` reads phase variables, unwraps every step into one turn around an expected step, and fits the
  slope of the unwrapped phase against time by least squares after a transient. It reads the period from the entry of
  the state, `2π` when there is none, or the `period` setting, so the circle map takes `period=1`.
- The kind `'plane'` reads a pair `(x, v)`, or one state and its derivative such as `oscillator.x` and
  `oscillator.x'`, and measures the angle `atan2(-(v - v0), x - x0)` around a centre, by default the time mean of the
  pair, so a clockwise oscillation in the phase plane, such as `x = cos ω t`, turns at `+ω`.
- The result holds the mean frequency of every series, in radians per unit time or per iteration, and its winding
  number, the turns per unit time, or the ratio to a `reference` frequency, such as the frequency of a drive, for
  Arnold tongues.
- A group of phases gives one value per member, labelled `name[i]`, so the frequencies of a Kuramoto population show
  which oscillators lock.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `trajectory-analysis`: adds the mean rotation frequency and the winding number of phases and of phase-plane
  angles, for flows and maps.

## Impact

- Code: a new module `src/skcomplex/core/analysis/_rotation.py`, re-exported from `skcomplex.core.analysis`, and an
  entry in the registry of `applicable_analyses` in `_discovery.py`.
- No new dependencies. NumPy gives `np.unwrap` with a `period` and `np.polyfit`.
- Docs: a subsection of Chaos and long-term behaviour in `docs/overview/user_guide/analyse.md` and a gallery example
  of the devil's staircase of the circle map.
- Not breaking.
