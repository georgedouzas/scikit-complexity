## MODIFIED Requirements

### Requirement: Linear program laws set algebraic states
An `ObjectiveLaw` linear in its variables SHALL set them, algebraic states, to an optimal solution of the linear program whose
constraints are the relations of the `ConstraintLaw`s that read them and whose objectives are its costs, solved in order with each optimum kept
within a relative 1e-9. Relations SHALL be linear in the variables with constant coefficients, and their other terms MAY
read states, parameters, and the time.

#### Scenario: Toy network optimum
- **WHEN** Raman's toy network of Table 8.2 is solved for its growth objective with every bound at 1000
- **THEN** the growth is 50 within 1e-9, and every balance is zero within 1e-9

#### Scenario: Domain-agnostic flow network
- **WHEN** a transport network with capacities on its routes is written as a program that maximises the flow from a
  source node to a sink node
- **THEN** the optimum equals the maximum flow of the same graph computed by NetworkX

#### Scenario: Lexicographic objectives
- **WHEN** a program maximises growth and then minimises the sum of the absolute values of its variables
- **THEN** the growth equals the single-objective optimum within 1e-9, and the sum is no larger than that of the
  single-objective solution

#### Scenario: Variable that is not algebraic
- **WHEN** a linear program names as a variable a state that a rate or an update law sets
- **THEN** a named error names the state and says to set it by the linear program, not by a rate or an update
