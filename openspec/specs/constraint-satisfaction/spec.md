# constraint-satisfaction Specification

## Purpose
Lets a user reveal clauses and cardinality constraints on the Boolean states of a group step by step and decide their
satisfiability incrementally.

## Requirements

### Requirement: Constraints are declared on the members of a group
`SatisfiabilityInteraction`, in the gallery script `plot_perceptron_satisfiability.py`, SHALL take the label of a group
whose state is Boolean and SHALL take `clauses`, tuples of literals, and `cardinalities`, tuples `(literals, bound,
sense)` that at least or at most a bound of its literals hold, where a literal is a member index from 1, negative for
its negation. Its label argument SHALL accept only the Boolean domain, so the domain check of the composite system
reports a state that is not Boolean.

#### Scenario: Perceptron pattern as a constraint
- **WHEN** a binary perceptron of 21 weights `w_i = ±1` must give the output `sigma` for a pattern `xi`
- **THEN** the pattern becomes the cardinality constraint `(literals, 11, 'at-least')` that at least 11 of the
  literals `w_i = sigma xi_i` hold

#### Scenario: Real state
- **WHEN** a `SatisfiabilityInteraction` names a group whose state is real
- **THEN** preparing the system, as `simulate` does, raises `RoleElementError` that names the label argument, the
  interaction, the group, the state, and its domain, and the compiler holds no check of its own for the class

### Requirement: Satisfiability is decided incrementally
`SatisfiabilityInteraction` SHALL reveal a set number of further constraints per step of discrete time, decide whether
the revealed constraints are satisfiable with one solver that keeps what it learned, set the states of the members to a
satisfying assignment when one exists, and report `satisfiable` and `revealed` every step.

#### Scenario: Small perceptron
- **WHEN** the perceptron of Bertin (2021 Ex. 6.4) with `N = 3` reveals its patterns one per step
- **THEN** the reported `satisfiable` at every step equals the result of enumerating all `2^3` weight vectors, and every
  assignment it sets satisfies the revealed patterns

#### Scenario: Capacity of the binary perceptron
- **WHEN** random patterns of 21 components are revealed one per step until the constraints become unsatisfiable, over
  20 replicates
- **THEN** the mean load `p/N` at the first unsatisfiable step lies between 0.7 and 1.0, near the critical load 0.83
