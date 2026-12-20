## MODIFIED Requirements

### Requirement: Translated modules have one shape
A translated module SHALL hold one system class, a function that returns one observable per auxiliary, and the run
settings as module constants, and SHALL import only `System`, `Interaction`, and the laws of the library. For a file
whose stocks are not subscripted and change only through flow variables, the class SHALL subclass `System` and build
each flow as an `Interaction`, with the flow table as a module value. Any other file SHALL define one element class of
the stocks and the constants.

#### Scenario: Auxiliaries are observables
- **WHEN** the SIR system is translated and simulated with the observables of its module
- **THEN** the trajectory records every auxiliary of the file under its snake-case name

#### Scenario: Flows only become a stock-flow system
- **WHEN** a file whose every stock changes only through flow variables, such as the SIR system, is translated
- **THEN** the module defines a subclass of `System`, imports nothing from a gallery module or from
  `skcomplex.systems.general`, and its run matches PySD within 1e-6

#### Scenario: A remaining rate keeps the element shape
- **WHEN** a file whose stock changes by `(target - stock) / adjustment_time` with no flow variable is translated
- **THEN** the module defines an element class of the stocks and an `Interaction` with a `DynamicLaw` that has a
  `rate`, and no flow interaction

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
