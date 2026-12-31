# Proposal

## Why

When the laws of an interaction read a path of an element that lacks the value, such as `tank.S`, the issue
`role-element` diagnoses it correctly, but its fix is one fixed text for every case: "give the element the value, such
as `Element('ball', states={'x': 0.0})`". An epidemic whose label argument names a tank that carries `level` suggests a
ball with `x`, which names neither the element nor the missing value (#172).

## What Changes

- The fix of a `role-element` issue for a missing value names the element and the missing value, such as
  "give `tank` the value `S`, such as `Element('tank', states={'S': 0.0}, constants={'level': 1.0})`".
- The fix of a `role-element` issue for a wrong kind of element keeps a fix about the kind, without the ball example.
- Both places that report the issue use the same fix: the census of the laws, which catches a missing attribute while
  it reads the laws, and the pass that compares the declared requirements with the element a path names.

## Capabilities

### New Capabilities

### Modified Capabilities

- `system-validation`: a new requirement says the fix of a `role-element` issue names the element and the missing
  value.

## Impact

- `src/skcomplex/engine/compile/_base.py`: `FIXES[RoleElementError]` becomes a fix for the wrong kind only, and a helper
  words the fix for a missing value.
- `src/skcomplex/engine/compile/_pass_compiler.py` and `src/skcomplex/engine/compile/_census.py`: both reports of a
  missing value use the helper.
- Tests of validation, and the README and troubleshooting pages where they describe the message.
