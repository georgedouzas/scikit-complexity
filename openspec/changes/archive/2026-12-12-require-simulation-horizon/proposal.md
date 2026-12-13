## Why

`simulate()` with no horizon runs to a default that each ready-made system keeps in the private class attribute
`_horizon`. That default is not in the signature, not in `get_params()`, not kept by `clone`, and not settable with
`set_params`, so a run depends on a value the user cannot see or change. scikit-learn has no hidden defaults of that
kind: what configures an estimator is a constructor parameter, and what a call runs on is an argument of the call. The
horizon is an argument of the call, like `X` of `predict(X)` or `fh` of sktime's `predict(fh)`, so the caller states it.
Not every system needs a tuned run either: 721 `_horizon` values in 405 modules are kept for convenience only.

## What Changes

- **BREAKING:** `simulate` requires `horizon` for every system that is not static. A call without one raises a
  `ValidationError` that shows how to pass an end time or frame times. A static system still needs none, since its one
  frame is its start time.
- **BREAKING:** `_horizon` is removed from `BaseSystem` and from every ready-made system, and no docstring states a
  default run any more.
- `replicate` and every other experiment that read `_horizon` require `horizon` the same way.
- The module writer of the Vensim and XMILE translators writes no `_horizon`. The module keeps the control section as
  the constants `START`, `UNTIL`, and `SAVE_EVERY`, and the frame times of the file as `HORIZON`, which a user passes
  to `simulate`.
- Every call in the source, the docstrings, the tests, and the gallery that relied on the default states the horizon
  it ran to, so every run keeps its frames.
- The gallery scaffold writes a horizon of its own and sizes its logging interval from it, instead of reading `until`
  and `dt`, which systems no longer have.

## Capabilities

### New Capabilities

### Modified Capabilities

- `simulation`: `simulate` takes its horizon from the call only.
- `model-catalog`: ready-made systems keep no tuned horizon.
- `model-library`: ready-made systems keep no tuned horizon, and rebases compare runs at one stated horizon.

## Impact

`src/skcomplex/core/systems/_base.py`, `src/skcomplex/core/experiments`, the module writer of
`src/skcomplex/core/engine/translators`, 405 modules of `src/skcomplex/systems`, about 1,060 calls in docstrings,
tests, and the gallery, and `docs/gallery_tools/_examples.py`.
