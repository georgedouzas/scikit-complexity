# Proposal

## Why

When a linear program has no solution, `InfeasibleError` should name the constraints that cannot hold together. A
relation in one variable, such as `direct <= 3`, compiles to a bound of its column, and the irreducible infeasible
subset of HiGHS then holds only that column. The message reads "the constraints none and the variables flows.direct",
so the user cannot see which relations conflict (#171). It also suggests "the policy `infeasible='zero'`" as if it
were an argument of the law, while the policy is the key `infeasible` of `objective_params`.

## What Changes

- The compiled program keeps, for each column, the relations that set its lower and upper bounds.
- `InfeasibleError` names every relation of the infeasible subset, the rows and the relations behind the bounds of its
  columns, and leaves out the word "none" when a part of the subset is empty.
- The message points to the policy as `objective_params={'infeasible': 'zero'}` or `'hold'`.

## Capabilities

### New Capabilities

### Modified Capabilities

- `constraint-based-models`: a new requirement says the error of an infeasible solve names the relations behind
  conflicting bounds and the policy key where it lives.

## Impact

- `src/skcomplex/engine/compile/_linear_programs.py`: the program builder records the relation of each bound.
- `src/skcomplex/engine/problems/_linear_program_kernel.py`: `_raise_infeasible` reads them and words the message.
- Tests of the linear program kernel, and the troubleshooting and linear programs pages if they quote the message.
