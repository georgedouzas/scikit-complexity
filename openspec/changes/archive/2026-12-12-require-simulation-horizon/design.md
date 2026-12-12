## Context

`BaseSystem._get_horizon` returns the call's horizon, else the class's `_horizon`, else the start time of a static
system, else raises. 721 assignments of `_horizon` sit in 405 modules, and about 1,060 calls of `simulate` pass no
horizon, in docstrings, tests, and the gallery. Many of those calls sit in loops over many systems, such as the catalog
tests, so no single text rewrite finds the value each one used.

## Decisions

- **Static systems keep needing no horizon.** Their one frame is the start time, so no value is tuned.
- **Calls are rewritten from what they ran.** A temporary hook in `_get_horizon` records the file, line, class, and
  value of every call that falls back on `_horizon` while the full suite, the doctests, and the gallery run. A script
  then adds `horizon=` to each recorded call that always used one class, written as the source expression of that
  class's `_horizon`, such as `np.arange(601) * 0.05`. This keeps every frame of every run.
- **Loops over many systems are fixed by hand.** A call that ran several classes passes a horizon that suits the test,
  such as a short end time for the catalog checks, or a value the loop reads from a table in the test.
- **The translator keeps the file's control section.** The constants `START`, `UNTIL`, and `SAVE_EVERY` stay in the
  written module, and `HORIZON` holds the frame times of the file, which the docstring of the class tells the caller to
  pass. They come from the model file, not from tuning.
- **The scaffold states its horizon.** `scaffold_example` writes `horizon=10` into the call it scaffolds, until a
  curator states the horizon the example needs, and `gallery_interval` counts the frames of that horizon.

## Risks / Trade-offs

- A call reached by no test, doctest, or example is not recorded. It raises the first time it runs, with a message
  that shows how to pass a horizon.
- A convention check rejects a class that sets `_horizon` in the source or the gallery, so the default does not come
  back. A call without a horizon needs no check of its own: it raises when its test, doctest, or example runs, and a
  static system may still call `simulate()`.
