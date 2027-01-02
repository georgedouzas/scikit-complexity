## RENAMED Requirements

- FROM: `### Requirement: Switches gate variables through adaptive parameters`
- TO: `### Requirement: Switches gate variables through adaptive constants`

## MODIFIED Requirements

### Requirement: Linear program laws set algebraic states
A `StaticLaw` whose `objective` is linear in the values of its `over` SHALL set them, algebraic states, to an optimal
solution of the linear program whose constraints are the relations of the `StaticLaw` constraints that read them and
whose objectives are its costs, solved in order with each optimum kept within a relative 1e-9. Relations SHALL be
linear in the variables with constant coefficients, and their other terms MAY read states, constants, and the time.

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
- **WHEN** a linear program names as a variable a state that the `rate` or the `update` of a `DynamicLaw` sets
- **THEN** a named error names the state and says to set it by the linear program, not by a rate or an update

### Requirement: Switches gate variables through adaptive constants
A bound SHALL be able to read adaptive constants with the domain `{0, 1}` through `either` and `both`, so that a
knock-out sets a constant to 0 at construction, between runs, or by the `update` of a `DynamicLaw` of another
component.

#### Scenario: Isozymes
- **WHEN** a reaction is bounded by `1000 * either(g1, g2)` and only `g1` is switched off
- **THEN** the reaction keeps its bound, and switching off `g2` as well sets it to zero

#### Scenario: Live knock-out
- **WHEN** the switch of an essential reaction is set to 0 between two runs of a program
- **THEN** the objective of the second run is zero within 1e-9

#### Scenario: Regulation gates a reaction
- **WHEN** the `update` of a `DynamicLaw` sets the switch of a reaction from a Boolean node that represses it, and the
  node is on
- **THEN** the next solve has that reaction at zero, and after the node turns off the reaction may carry flux

### Requirement: Programs solve where their variables are read
A program beside rate laws under continuous time SHALL solve once per evaluation of the drift, before the rates that
read it. A program alone or beside update laws under discrete time SHALL solve once per step, before the updates. A
program alone under static time SHALL solve once per frame in the static form of `add-static-models`.

#### Scenario: One solve per evaluation
- **WHEN** three rate laws read variables of one program and the drift is evaluated once
- **THEN** the program is solved exactly once

#### Scenario: Static program
- **WHEN** a system under static time holds only a program
- **THEN** each frame solves it once from the current constants
