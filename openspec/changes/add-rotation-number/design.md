## Context

The analyses of `src/skcomplex/core/analysis` are functions of a source with `kind`, `kind_params`, and, where they
read series, `variables`, checked with `_get_kind_params` against a `KINDS` table, as `lyapunov` and `section` do.
`_read_series` of `_base.py` reads named series of a trajectory, or the columns of an array with the times
`0, 1, 2, ...`, and labels the members of a group `name[i]`. Every state has an `Entry` whose `period` holds the
period it wraps around, `2π` for `oscillators.theta` of `KuramotoSystem`, and `_get_phase_states` lists the states with
the role `'phase'`. A second-order state `x` has its derivative `x'` as a state of its own, as `oscillator.x'` of
`VanDerPolSystem` shows.

## Goals / Non-Goals

**Goals:**
- One analysis for the mean frequency and the winding number of flows and maps, from phases or from phase-plane
  angles.
- Results per series and per member, so frequency plateaus and locked clusters can be read off one call.

**Non-Goals:**
- Phases of a scalar signal through the Hilbert transform or through Poincare sections. A user who needs them can
  build the phase series with `section` or SciPy and pass it to the kind `'phase'`.
- Rotation numbers of maps computed from the lift of their law. The analysis reads series, and the expected step
  resolves the turn of a map, as below.

## Decisions

- **A new analysis `rotation_number`, with the kinds `'phase'` and `'plane'`.** The two kinds compute one quantity
  from two readings of the data, as the kinds of an analysis family do. `alignment` is rejected as the home. It
  returns an order per frame, not a rate over time, and its kind `'mean-rotation'` measures how agents turn about
  their centre. The name follows the issue and the term of the field.
- **Settings.** Both kinds read `transient`, the time left out at the start, 0 by default, `dt`, the time between
  rows of an array, 1 by default, and `reference`, a frequency the winding number is divided by, or `None`. The kind
  `'phase'` also reads `period`, `None` for the period of the entry or else `2π`, and `expected_step`, the phase
  advance per frame that unwrapping centres on, 0 by default. The kind `'plane'` reads `center`, `None` for the time
  mean of the pair.
- **Unwrapping around an expected step.** Each step `d` of a series is replaced by `d - P round((d - s) / P)`, where
  `P` is the period and `s` the expected step, so every step lies within half a period of `s`. With `s = 0` this is
  `np.unwrap(period=P)`. A map can turn more than half a turn per iteration, as the circle map with `Omega = 0.6` does,
  so its expected step is `Omega`. A flow sampled at less than half a turn per frame needs no setting.
- **Least-squares slope.** The mean frequency is the slope of `np.polyfit(t, phase, 1)` after the transient. It
  averages over the whole run and is less sensitive to the end points than `(phase[-1] - phase[0]) / T`.
- **Clockwise sign in the plane.** The angle is `atan2(-(v - v0), x - x0)`. For `x = cos ω t` and `v = x' = -ω sin ω t`
  it is `ω t`, so the usual motion of an oscillator in its phase plane has a positive frequency, which matches the
  Synchronization chapter of Datseris and Parlitz.
- **Variables.** For `'phase'`, `variables=None` takes the states that `_get_phase_states` lists, or the states whose
  entry has a period, and else raises `AnalysisError`. An array gives one phase per column. For `'plane'`, the
  variables are a pair, or one state whose derivative `name'` is a state too, and an array has two columns.
- **Result.** `RotationNumberResult` holds `frequencies`, `winding_numbers`, and `labels`, one entry per series, and
  its docstring lists the fields.
- **Libraries surveyed.** NumPy has `np.unwrap` and `np.polyfit`, which this analysis wraps. `neurokit2` and
  `pyleoclim` give instantaneous phases of signals but no rotation numbers of trajectories.
  `DynamicalSystems.jl` has no Python surface. No library returns the winding number of a series, so the analysis is
  a short adapter over NumPy.
- **Placement.** The analysis measures what oscillators of physics, biology, neuroscience, and engineering share, and
  maps of mathematics, so it goes to `skcomplex.core.analysis` by the placement rule.

## Risks / Trade-offs

- [Coarse sampling of a flow] → A frame step of more than half a turn makes unwrapping pick the wrong turn. The
  docstring states the bound, and `expected_step` fixes a known rate.
- [Centre outside the cycle] → An orbit that does not enclose the centre has a winding of 0, which is correct for the
  angle around that centre. `center` lets the user choose it.

## Migration Plan

None. The analysis is new.
