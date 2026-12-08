## Context

`basin_stability` in `src/skcomplex/core/experiments/_basin_stability.py` draws its rows with `_get_rows(bounds,
'random', n, random_state, integers)` of `_designs.py`, one scalar per path. In the serial path `_run_experiment`
hands every row to `_split_paths` of `_runs.py`, which checks each path against the state and parameter layouts of the
compiled problem with `layout.has(name)` and keeps the value as it is. The scalar is then broadcast over the shape of
the state, so every component starts from the same value. In the vectorised path `_run_replicated` of
`_replicate.py` gets one array of shape `(n,)` per path, which cannot fill a state of shape `(2,)` per member, and
NumPy fails on the reshape.

Every state has an `Entry` of `core/engine/problems/_entry.py` with its `shape`, `members`, and `period`, so the
components of a path are known before any run. `_read_series` of `core/analysis/_base.py` already labels the
components of a vector or group variable `name[i]`.

The labels come from `result['score_label'].tolist()`. The score column is built by `_stack` of `_runs.py`, which
stacks equal-shaped values into one array, so tuples become rows of a 2D array and `tolist()` gives lists.

The process executor defect of the issue is gone: commit `ebfbc0990` replaced the local `attractor` with the scoring
mapping `{'label': classifier}`. `map_calls` of `_utils.py` already turns a dead worker into `ExperimentError`.

## Goals / Non-Goals

**Goals:**
- Samples fill the whole box of a vector state, in serial and vectorised runs alike.
- One grammar of indexed paths for every experiment, resolved in one place.
- Errors that name the path and the shape, or the classifier and the remedy.

**Non-Goals:**
- Slices such as `bob.x[0:2]` or names of components such as `bob.x.y`. Single indices cover the issue.
- Vectorised runs of groups, fields, and networks. That is `add-batched-runs` (#83, which folds in #135).

## Decisions

- **Expand a vector range into its components.** Before `_get_rows`, `basin_stability` replaces a range on a path
  whose entry is not a scalar by one range per component, `path[i]`, in C order, unless an indexed path already
  names that component. The design then draws every component on its own, and a row holds what the run starts from.
  Rejected: an error for a range on a vector state, which the issue allows. It would make the common call fail when
  its meaning is clear, since an initial state is a point of the full state space.
- **Indexed paths resolve in `_split_paths`.** A private `_parse_index(path)` splits `bob.x[1]` into `bob.x` and
  `(1,)`. `_split_paths` gathers the indexed entries of a row by base path, starts from the initial value of the
  problem for that path, and sets each component, so every experiment that runs rows (sweeps, scenarios, sensitivity,
  basin stability) gains indexed paths at once. The integer check of `basin_stability` reads the entry of the base
  path. Rejected: resolving indices inside `basin_stability` alone, which would hold the grammar twice once sweeps
  need it.
- **The vectorised path assembles per-member arrays.** `_run_replicated` takes the indexed columns, builds one array
  of shape `(n, *shape)` per base path from the initial value, and passes it to `_replicate_prepared`, which already
  takes one row per member. A column of the wrong shape raises `ValidationError` from `_replicate_prepared`, whose
  message names the path, the shape, and the shape it needs. If `add-batched-runs` removes `_replicate.py` first, the
  same assembly feeds the leading run axis of the batched states.
- **Check the classifier before the runs.** With `executor='process'` or a `ProcessPoolExecutor`, `basin_stability`
  calls `pickle.dumps(classifier)` once in a private `_check_picklable` and raises `ExperimentError` on
  `pickle.PicklingError`, `AttributeError`, or `TypeError`, the errors pickling raises for local objects. The message
  names the classifier by its `__qualname__`. Rejected: `cloudpickle`, a new dependency for a case the standard
  library reports clearly once the message says what to do.
- **Read labels as objects.** `basin_stability` reads the labels as `list(result['score_label'])` when the column is
  one-dimensional, and else rebuilds them as tuples, so the type the classifier returned survives. A label that
  is not hashable raises `ValidationError` naming the label.
- **Libraries surveyed.** No library is needed. NumPy gives `np.ndindex` for the components, and the standard library
  gives `pickle` and `re` for the check and the index grammar.

## Risks / Trade-offs

- [Wider rows] → A state of 1000 members gives 1000 entries per row. The rows stay one mapping per run, and the result
  is what the user asked for. A test bounds the cost at 100 members.
- [Changed samples for vector states] → Seeded results of vector states change, from the diagonal to the box. The
  changelog states it as a fix. Scalar states draw the same samples as before, which the existing test
  `test_double_well_basins_are_symmetric` pins.

## Migration Plan

None. Scalar paths behave as before. A user who wants the old diagonal passes one value per run through `sweep`.
