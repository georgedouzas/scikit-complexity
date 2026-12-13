## Why

Two parts of `calibrate` spend time that gives nothing back. The local point fit runs SciPy on the raw parameters, so a
fit of parameters of very different sizes, such as a kill rate near `1e-10` beside a growth rate near `0.1`, takes
tiny steps in one of them and uses up its evaluation budget: the twin calibration of the immuno-oncology gallery
example needs 250 evaluations, while the same fit in units of the bounds needs 28 and lands on the same estimates.
Every posterior method also runs its predictive check, up to 200 more simulations, whether or not anyone reads
`predictive`: about 27 seconds of the differentiable COVID example and 60 of the 504 runs of the cell cycle example.

## What Changes

- The local point fit works in units of its bounds, 0 at the lower bound and 1 at the upper one, with every loss. Its
  estimates move by the tolerance of the optimiser.
- The predictive check of a posterior result runs when `predictive` is first read, and once only. It holds the same
  values as before. The result keeps the function that runs it in `predictive_check`.
- ABC-SMC runs its candidates on the `executor` of `calibrate`, which so far ran only the replicates of one candidate,
  so a calibration of a slow agent-based model can use every core. Such a run does not repeat, since pyabc reseeds
  every job. The loader of generated code registers a module only once its code has run, so threads that compile the
  same system at once no longer read a half-loaded module.
- The objective of a calibration reuses the values of a run asked for again with the same parameter vector and seed,
  as finite differences and the final re-simulation of an estimate do, instead of compiling and simulating the
  candidate again. Results are identical.

## Capabilities

### New Capabilities

### Modified Capabilities

- `experiments`: the local fit searches in units of the bounds, the predictive check runs when it is first read, and
  ABC-SMC runs its candidates on the executor, and a repeated candidate reuses its run.

## Impact

`src/skcomplex/core/experiments/_calibration.py`, `src/skcomplex/core/engine/problems/_source_loader.py`, and their
tests. The off-lattice tumour example drops its ABC section, which takes about 250 seconds on one core, while the
gallery runs examples as `__main__`, which process workers on macOS run again.
