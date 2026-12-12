## Context

`RerunObserver._apply` logs `parameters/<name>` for every parameter of rank up to 2 at every logged frame. Rerun keeps
the latest value of an entity on a timeline, so a value logged once stays visible until the next one.

## Decisions

- **Log on change.** The observer keeps the value it last logged for each parameter, reset when it is prepared, and
  logs a parameter at a logged frame only when it has no value yet or the new value differs, compared with
  `np.array_equal`. A time series of a constant parameter then holds one point, and a changed parameter gets a point
  at each frame where it changed.
- **No static logging.** A parameter can change during a run, through a live update or a control, so it stays on the
  timelines rather than being logged as static.

## Risks / Trade-offs

- A time series view of a constant parameter shows one point instead of a flat line. The parameter view is off by
  default, and its value is still read at every time from the latest point.
- Comparing values costs a copy and a comparison per parameter and logged frame, far less than logging them.
