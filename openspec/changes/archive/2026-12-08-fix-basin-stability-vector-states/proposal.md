## Why

Issue #121 reports two defects of `basin_stability`.

1. **Vector states.** One value is given to all components of a vector state, so samples lie on the diagonal x = y,
   with no error:

   ```python
   from skcomplex.core.experiments import basin_stability
   from skcomplex.systems.physics.mechanics import MagneticPendulumSystem
   b = basin_stability(MagneticPendulumSystem(), {'bob.x': (-2, 2)}, lambda tr: 0, n=3, until=1)
   b.rows  # one value per sample, used for both components
   ```

   With `vectorized=True` it failed instead: "bob.x = an array of shape (n,) ... for a group of n members of shape
   (2,)". The issue expects per-component ranges, for example `{'bob.x[0]': ..., 'bob.x[1]': ...}`, or an error.
   Passing a factory that takes x and y works around it.
2. **Process executor.** `basin_stability(MagneticPendulumSystem, {'x': (-2, 2), 'y': (-2, 2)}, cls, n=4,
   executor='process')` raised "AttributeError: Can't get local object 'basin_stability.<locals>.attractor'", because
   the local function cannot be pickled.

### State on the current code (2026-12-07, after `simplify-user-specs`)

- `MagneticPendulumSystem` no longer has a vector state. Its bob is `Element(label='bob', values={'x': 1.0, 'y':
  1.5})`, two scalar states, so the snippet of the issue now samples `bob.x` alone and leaves `bob.y` at 1.5, in both
  modes. The defect itself remains for every state of shape `(2,)` or of many members. A system of one element with
  `values={'x': np.array([1.0, 1.5])}` and the rate law `x' = -x` reproduces it:
  - serial: `rows = [{'bob.x': 0.548}, {'bob.x': -0.921}, {'bob.x': -1.836}]`, and the initial states the runs start
    from are `[0.548 0.548]`, `[-0.921 -0.921]`, and `[-1.836 -1.836]`, on the diagonal with no error.
  - `vectorized=True`: `ValueError: cannot reshape array of size 9 into shape (3,newaxis,2)`, a raw NumPy error.
  - `{'bob.x[0]': (-2, 2), 'bob.x[1]': (-2, 2)}`: `ValidationError: bob.x[0] is neither a state nor a parameter of the
    system. Available paths are: bob.x.`
  - The same happens to the node states of a network element: `TippingCascadeNetworkSystem(graph=nx.path_graph(2))`
    with `{'elements.x': (-2, 2)}` starts both nodes from one value, such as `[0.548 0.548]`.
- The process executor defect is fixed. Commit `ebfbc0990` (score experiments by name) removed the local `attractor`.
  `basin_stability(MagneticPendulumSystem, {'x': (-2, 2), 'y': (-2, 2)}, cls, n=4, until=1, executor='process')` with
  a module-level `cls` returns `{0: 1.0}` under a main guard. A lambda classifier still fails, with the raw
  `PicklingError: Can't pickle local object <function main.<locals>.<lambda>>`, which does not say what to do.
- Found while reproducing: a classifier that returns a tuple, such as `('a', 1)`, fails in the serial path with
  `TypeError: unhashable type: 'list'`, because the labels column is stacked into a 2D array and read back with
  `tolist()`.

## What Changes

- `basin_stability` samples every component of a state that is not a scalar on its own, so a range on `bob.x` of
  shape `(2,)` draws a point of the plane, not of the diagonal. A row records one entry per component, `bob.x[0]` and
  `bob.x[1]`, the labels `_read_series` already gives the components.
- Every experiment that takes dotted paths accepts an indexed path `path[i]` (or `path[i, j]` for a state of two
  axes) that names one component of a vector state or one member of a group. An indexed range overrides the range
  of its whole path, and a component that no path names keeps the initial value of the system.
- An index out of range, or an index on a scalar state, raises `ValidationError` naming the path and the shape.
- The vectorised path assembles the components into one array per member, so `vectorized=True` gives the same rows
  and labels as the serial runs, and raises a named error, not a NumPy error, for values of the wrong shape.
- With `executor='process'`, a classifier that cannot be pickled raises `ExperimentError` before any run, naming the
  classifier and telling the user to define it at module level or to use `executor='thread'`.
- Labels keep their type, so a classifier may return any hashable value, a tuple included.
- A regression test pins the fixed process executor defect.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `experiments`: basin stability samples every component of a vector state, experiments accept indexed paths,
  classifiers are checked for the process executor, and labels keep their type.

## Impact

- Code: `src/skcomplex/core/experiments/_basin_stability.py` (component expansion of the bounds, label reading, the
  picklability check), `src/skcomplex/core/experiments/_runs.py` (`_split_paths` resolves indexed paths),
  `src/skcomplex/core/experiments/_replicate.py` (indexed values in the vectorised path).
- Interplay: `add-batched-runs` removes `_replicate.py`. If it lands first, the vectorised task applies to the
  batched states instead, and the scenario stays the same. `add-batched-runs` (#83, which folds in #135) builds on the
  indexed paths of this change.
- API: additive. A range on a vector state changes from the diagonal to the full box, which is the behaviour the
  docstring already promises, so it is a bug fix and not a break.
- No new dependencies. Docs: the basin stability section of the run experiments page.
