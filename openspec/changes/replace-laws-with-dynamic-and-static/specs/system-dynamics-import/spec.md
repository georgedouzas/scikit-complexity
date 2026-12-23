## MODIFIED Requirements

### Requirement: Translated modules have one shape
A translated module SHALL hold one element class whose states are the stocks and whose parameters are the constants, one
system class, the flow table `FLOWS`, one observable per auxiliary under the element, and the run settings as module
constants, and SHALL import only public names of the library.

#### Scenario: Auxiliaries are observables
- **WHEN** the SIR system is translated and simulated with the observables of its module
- **THEN** the trajectory records every auxiliary of the file under `<element>.<snake-case name>`

#### Scenario: Flows only become a stock-flow system
- **WHEN** a file whose every stock changes only through flow variables, such as the SIR system, is translated
- **THEN** the module defines the element class, the table `FLOWS`, and a subclass of `BaseSystem`, imports nothing
  from a gallery module or from `skcomplex.systems`, and its run matches PySD within 1e-6

#### Scenario: A remaining rate keeps the element shape
- **WHEN** a file whose stock changes by `(target - stock) / adjustment_time` with no flow variable is translated
- **THEN** the module defines an element class of the stocks and an `Interaction` with a `DynamicLaw` that has a
  `rate`, and no flow interaction

### Requirement: Flows become named transfers
Every flow variable SHALL become a row of `FLOWS`, the stock it leaves, the stock it enters, and its amount, and a
`DynamicLaw` labelled by the flow, which the interaction `flows` returns, whose `rate` is the amount and whose mapping
target is `{source: -1, sink: +1}`, or the one stock of a flow with the environment, so the trajectory reports every
flow as `<element>.<flow>`.

#### Scenario: SIR flows are named transfers
- **WHEN** an SIR system whose infection flow leaves susceptible and enters infected is translated and run
- **THEN** its row of `FLOWS` starts with `('susceptible', 'infected')`, its `DynamicLaw` takes the target
  `{susceptible: -1, infected: +1}`, the trajectory reports it as `<element>.infection`, and an invariant on the total
  population holds

#### Scenario: Loops of a translated system
- **WHEN** a user lists with `loops` the feedback loops of a translated population system with births and deaths
- **THEN** the result holds one reinforcing loop through births and one balancing loop through deaths

### Requirement: Remaining rates become relaxations or rates
The part of a stock's net rate that no flow variable holds SHALL become an `Interaction` with a `DynamicLaw` whose
`rate` is that part. When it has the goal-seeking form `(goal - stock) / time`, the module SHALL write the goal and the
time as their own functions and the rate as `(goal - stock) / time` of them, and otherwise it SHALL write the remaining
rate as one function.

#### Scenario: Goal seeking becomes relaxation
- **WHEN** a system whose stock changes by `(target - stock) / adjustment_time` with no flow variable is translated
- **THEN** the stock's law is a `DynamicLaw` whose `rate` is `(target - stock) / adjustment_time`, the module holds
  the goal and the time as functions, and its run matches PySD within 1e-6

#### Scenario: No relaxation class
- **WHEN** the module of any translated system is read
- **THEN** it imports no relaxation interaction, since the library has none
