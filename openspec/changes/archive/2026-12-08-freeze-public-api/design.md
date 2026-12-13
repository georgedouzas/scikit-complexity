## Context

The release is on hold until the open changes settle. The agreed order (2026-12-07) is #131 and #134, then #143
followed by #128, #127, #113 and #115, then this change, so the frozen surface is the final one and no breaking change
is queued behind the freeze.

## Decisions

- **No deprecation cycle (user, 2026-12-07).** Below 1.0 the library follows semantic versioning as it allows: a minor
  release may rename or remove a public name, parameter, method or result field, and lists every such change under
  "Breaking changes" in the changelog, from the `BREAKING CHANGE` footers of the commits. A patch release never
  breaks the public surface. There is no deprecation helper and no `FutureWarning` period, which scikit-learn uses
  but which would slow a library that has no users yet.
- **The surface is the `__all__` lists.** A name outside every `__all__` is private and carries no promise, as in
  scikit-learn.
- **Final review (user, 2026-12-08).** A name stays public when something outside its package reads it, since the
  systems of the library are written with public classes only, and a package that brings a form of its own needs the
  problems it compiles into. The engine counts as one package, as the constitution says, so `problems` keeps the
  problems, layouts, kernels, and frames that the systems and the analyses read, its bases, and `AgentSnapshotResult`,
  which runs return to users. It drops the compiler records `DiffusiveLimit`, `KernelScope`, `LinearTerm`,
  `LoweredKernels`, `Partition`, and `Reference`, which only the engine reads. `compile` keeps all its names, since
  its rules serve the automata and `HilbertSpaceError` reaches users. `engine.types` exports the seven aliases that
  the systems, the analyses, and the experiments read, and `engine.enums` becomes the private module `_enums`. Every
  other `types` module exports the aliases that the guide, the gallery, or another package uses. The modules
  `core.enums`, `core.errors`, `core.base`, and `components.base` export all their names. The interactions and
  elements of the system packages stay public, since custom systems are composed from them.
- **One check keeps docs and exports equal.** The convention check compares the API reference with the `__all__`
  lists, so neither drifts.

## Risks / Trade-offs

- A user upgrading across a minor release may see code break without a warning first. The changelog's "Breaking
  changes" section is the only notice, so every breaking commit MUST carry its footer.
