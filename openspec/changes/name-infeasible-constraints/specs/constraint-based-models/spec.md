## ADDED Requirements

### Requirement: The error of an infeasible solve names its relations
`InfeasibleError` SHALL name each relation of the irreducible infeasible subset, including a relation in one variable
that compiles to a bound of its column, and SHALL leave out a list that is empty instead of naming it "none". Its fix
SHALL name the policy as the key `infeasible` of `objective_params`.

#### Scenario: Conflicting bounds of one variable
- **WHEN** a program bounds the variable `direct` by `direct <= 3` and `direct >= 5`, and no other relation conflicts
- **THEN** solving raises `InfeasibleError` whose message names both relations and the variable `direct`, and does not
  contain the word "none"

#### Scenario: Policy named where it lives
- **WHEN** an infeasible solve raises `InfeasibleError`
- **THEN** its message names `objective_params` and the key `infeasible`, with the values `'zero'` and `'hold'`
