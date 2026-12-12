## Context

Profiles of the four slow examples showed per-call work that repeated identical work: Mesa parameter reads resolved
the member, its group, and its column on each of 8M calls; the printer printed shared Sage subexpressions, whose
written-out form is about 100 times larger than their distinct parts; and each growth of a run called the full
compiler once only to read the declared tree.

## Decisions

- **Run-local caches.** The Mesa read cache and the printer caches live for one run or one print and are rebuilt when
  the array they view is replaced, so live changes and in-place writes still show. Unusual reads fall back to the
  former path, keeping every error message.
- **Integer printer keys.** A key is a number given out once per distinct structure: a leaf by its hash and printed
  text, a compound by its hash, operator, and operand keys. Keys built on Sage's trivial equality were rejected
  because they merge `x + 1` and `x + 1.0` and would change the generated code.
- **Validate once per growth.** The compiler exposes the declared tree without an issue search, and the grown system is
  validated by its own compile.
- **Declarations by identity.** An interaction recomputes the variables it declares from data only when an attribute is
  set to another object, as `set_params` does, which is how `DeclaredElement` already treats its arguments.
- **Not done.** Reusing a compiled problem across parameter values is not bit-identical: compiles fold parameter
  values read as Python floats into literals and read values in several passes, and the engine does not track which.

## Risks / Trade-offs

- Changing an argument of an interaction in place, such as one entry of its `roles`, is no longer seen until an
  attribute is replaced; users change components through `set_params`.
- The caches hold references for one run, a small memory cost.
