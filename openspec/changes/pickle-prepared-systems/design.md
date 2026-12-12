## Context

`BaseSystem.prepare` compiles the components into a problem whose fields include generated functions, which do not
pickle. Data binding looks names up in `_get_variables`, which lists states,
parameters, and observables, while the Mesa solver records the declared `_reports` of interactions and agents in every
frame under `<path>.<name>`.

## Decisions

- **Unprepared systems cross processes.** A coverage worker returns its calibration with the fitted system replaced
  by `clone` of it, which keeps the fitted parameters and drops what `prepare` compiled. Pickling hooks on
  `BaseSystem` would compile again on load, but the conventions forbid magic methods, and only coverage sends systems
  back from workers.
- **Reports are observables.** `_get_variables` adds `<path>.<name>` for every report of the interactions and agents
  of the problem, with the kind `observable`, the same names the Mesa solver records. Their default role over time is
  compare, as for any observable.

## Risks / Trade-offs

- The calibrations of a coverage result must be prepared before they simulate.
- A system whose settings hold objects that do not pickle still does not pickle; that is unchanged.
