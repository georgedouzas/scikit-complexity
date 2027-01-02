# Design

## Context

`_LinearProgramBuilder._set_bound` turns a relation in one variable into a bound of its column, and keeps no trace of
the relation. `_raise_infeasible` asks HiGHS for an irreducible infeasible subset, maps its rows to
`program.constraints`, and its columns to `program.names`. When the conflict is between two bounds of one column, the
subset has no rows, so the message says "the constraints none".

## Decisions

- The builder records, per column, the text of the relation that set the current lower bound and the one that set the
  current upper bound, in two tuples of the compiled program beside `constraints`. A tighter bound replaces the
  relation it supersedes, so the record always names the relation that binds.
- `_raise_infeasible` names the relations of the subset rows, then for each subset column the relations of its bounds
  that HiGHS marks as part of the subset (`col_bound_` of the IIS), and the variables. A list that is empty is left out
  of the sentence instead of reading "none".
- The fix reads "Relax one of them, or set the key `infeasible` of the `objective_params` of the objective to `'zero'`
  or `'hold'`."

## Risks

- HiGHS may return a subset without bound flags on some versions. Then every recorded bound of a subset column is
  named, which can list one relation too many but never misses the conflict.
