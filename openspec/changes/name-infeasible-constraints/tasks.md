# Tasks

## 1. Name the relations of an infeasible program

- [ ] 1.1 Record in the compiled linear program the relation that sets the lower and the upper bound of each column,
  replacing it when a tighter bound supersedes it, and verify the existing linear program tests pass
- [ ] 1.2 Name the relations of the subset rows and of the subset column bounds in `InfeasibleError`, leave out an empty
  list instead of "none", and point to `objective_params={'infeasible': ...}`, and verify the scenarios "Conflicting
  bounds of one variable" and "Policy named where it lives" with new tests, and "Raised infeasibility" with the
  existing one
- [ ] 1.3 Update any page of the user guide that quotes the message, and verify the doctests, the pages, ruff, black,
  mypy, and the conventions check pass
