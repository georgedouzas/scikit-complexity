## Context

Change #81 (`simplify-user-specs`) already merged `compile/passes` into `compile`, folded the solver variants into `method` options and made engine records private. This change goes further, inside the engine only.

## Decisions

- No package moves, splits or new packages without the user's approval.
- Behaviour is unchanged, so no test changes except tests of removed private code.
