## Context

`_fit_local` calls `least_squares` with `x_scale='jac'`, or `minimize`, on the raw parameter vector within the box of
the bounds. `_posterior_result` calls `get_predictive`, which runs up to `PREDICTIVE_DRAWS` seeded simulations.

## Decisions

- **Box units.** The fit maps `u` in `[0, 1]` to `low + u * (high - low)`. The box is always finite, since it is the
  pair of a uniform prior or the central 99.9% of any other prior, so the map is defined for every bound. All three
  local optimisers use it, since each is sensitive to the scale of its parameters.
- **A cached property.** `predictive` is a cached property of the result that calls `predictive_check`, a partial of
  the objective's `get_predictive`, on its first read and keeps the values. Its draws use their own seed, so reading
  it later or never does not change any other result. A result sent to another process carries the partial, so the
  check runs where it is read. A lazy mapping was rejected, as the conventions forbid magic methods.

- **Candidates on the executor.** pyabc's `ConcurrentFutureSampler` takes the pool of the executor, built and closed
  by `calibrate` for `'thread'` and `'process'`, with as many candidates in flight as the pool has workers. The model
  of a candidate simulates on a copy of the objective whose executor is `'serial'`, so no pool runs inside a worker,
  and draws its seed from a fresh generator, since pyabc reseeds NumPy in every job and copies of one generator would
  give every worker the same seeds. The serial path keeps its seeds from the random state.
- **Whole modules only.** `SourceLoader` runs the code of a module before it puts it in `sys.modules`, and names its
  temporary file by process and thread, so two threads that compile the same system write and load whole modules.
- **Repeated candidates.** The objective keeps the values at the data times of up to 256 runs, keyed by the exact
  bits of the parameter vector and the seed, in a module-level weak dictionary keyed by the objective, behind a lock
  for thread pools. A copied or pickled objective carries none, and the runs go with the objective. A candidate is a function of its values and seed, so a kept run equals a new one. Reusing a compiled
  problem across parameter values was rejected: compiles fold parameter values read as Python floats into literals.

## Risks / Trade-offs

- Local estimates move by the tolerance of the optimiser, so a test that pins digits of a local fit may need a new
  value.
- A result keeps its objective alive until its check is read.
- A parallel ABC-SMC run does not repeat from its seed.
- A gallery example cannot run on processes, since the gallery runs it as `__main__` and a process worker on macOS
  runs `__main__` again, so the off-lattice tumour example loses its calibration section.
