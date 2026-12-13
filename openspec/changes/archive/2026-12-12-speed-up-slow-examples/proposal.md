## Why

Five gallery examples ran past the 60 s budget, each because of a hotspot in the library rather than in the example:
Schelling spent most of its run reading agent parameters through the Mesa solver, cocoa spent 33 s compiling three
systems in the expression printer, the growing catalytic network of tap catalysis validated the whole system twice
on every growth and re-read the declarations of its interactions each time, and the active and passive flocking ran the
same neighbour search once for every component of its forces at every step.

## What Changes

- The Mesa solver caches, per run, a view of each member parameter's rows, so reading one agent's value is a lookup and
  an index. Rules read one law argument with `_get_law_param` instead of all of them through `get_params`. The
  Schelling relocation and block rules count neighbours and accept moves with plain Python arithmetic.
- The expression printer keys each distinct subexpression once per run, with an integer key built from its operator and
  the keys of its operands, instead of printing every subexpression. Lowering complex values checks each distinct
  subexpression once for the imaginary unit.
- Growing a run no longer runs a separate validation pass: the declared tree comes from the compiler without an issue
  search, and the recompile of the grown system validates it. An interaction keeps the variables it declares from
  data until one of its attributes is set to another object. Signatures of laws, interactions, and declared elements are
  read once per class. A topology kernel finds its first free row with `argmin`.
- The Numba backend runs a metric neighbour search once per call of its reductions and reuses its rows for every later
  reduction over the same members and neighbourhood, such as the components of a vector force. Searches that read the
  parameters, such as edge rows, still run every time.
- Every trajectory stays identical, and so does the generated code apart from the reused searches. The five examples
  run in 23 to 49 s.

## Capabilities

### New Capabilities

### Modified Capabilities

- `system-modeling`: an interaction reads its declarations again when one of its attributes is replaced.

## Impact

`engine/solvers/_mesa.py`, `components/base.py`, `components/interactions/_base.py` and `_interaction.py`,
`components/laws/_base.py`, `engine/problems/_expression_printer.py`, `_declared_element.py`, `_topology_kernel.py`,
`engine/types.py`, `engine/compile/_complex.py`, `_base.py`, `_pass_compiler.py`, `_state_inference.py`,
`engine/runtime/_simulations.py`, `engine/backends/_numba_printer.py`, `systems/social/segregation/_schelling.py`, and their tests.
