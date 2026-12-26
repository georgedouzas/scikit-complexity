## RENAMED Requirements

- FROM: `### Requirement: Free names reach interactions as parameters do`
- TO: `### Requirement: Free names reach interactions as constants do`

## MODIFIED Requirements

### Requirement: Bindings give each data variable a system variable and a role
A system SHALL take the constructor parameter `bindings`, a dict from a data variable to a pair of a dotted system
variable and a role, one of `'start'`, `'drive'` and `'compare'`, such as
`{'obs': ('agent.observation', 'drive')}`. A data variable with no binding SHALL bind to the system variable of the same
name. An unknown role or system variable SHALL raise a `ValidationError` naming the binding and the accepted values.

#### Scenario: Explicit binding of a free name
- **WHEN** a system with `bindings={'temperature': ('forcing.F', 'drive')}` is prepared with data that holds
  `temperature` over time
- **THEN** the constant `forcing.F` takes the values of `temperature` during the run

#### Scenario: Unbound free name
- **WHEN** data holds the variable `rain`, which no binding names and which is no variable of the system
- **THEN** preparing raises a `ValidationError` that names `rain` and lists the variables of the system

### Requirement: Roles default from the variable and the data
A binding without a role SHALL take a default: a constant SHALL drive, a state given at one time SHALL start, and a
state or an observable given over time SHALL compare. A value that the rules of an interaction or an agent declare in
`_reports` SHALL be an observable under the path `<owner>.<name>` that the trajectory records. `prepare` SHALL keep the
bindings it resolved, with their roles, in `bindings_`.

#### Scenario: Defaults of a forecast
- **WHEN** a system is prepared with data that holds `forcing.F` over time, `ocean.T` at time 0 and `ocean.T_obs`, an
  observable, over time
- **THEN** `bindings_` gives `forcing.F` the role drive, `ocean.T` start and `ocean.T_obs` compare

#### Scenario: Report of a market
- **WHEN** a Brock-Hommes market is prepared with data that holds `pricing.deviation`, the reported deviation of the
  price, over time
- **THEN** `bindings_` gives `pricing.deviation` the role compare, and calibration fits the market to it

### Requirement: Free names reach interactions as constants do
A data variable bound to a constant of an interaction by its dotted path SHALL reach the laws of that interaction as
the value of that constant at each step, so a law reads data and constants in one way.

#### Scenario: Features of a learned law
- **WHEN** an interaction `fit` with the constants `X` and `y` read by its laws is prepared with
  `bindings={'features': ('fit.X', 'drive'), 'labels': ('fit.y', 'drive')}`
- **THEN** at each step its laws read the rows of `features` and `labels` for that step

### Requirement: Drive data sets variables as the run goes
A variable with the role drive over `time` SHALL set its system variable at every frame to the data value at the last
data time at or before the frame time, and before its first data time to the value the system holds. Driven values
SHALL be checked against the domain of their variable and SHALL be recorded in the trajectory.

#### Scenario: Forcing of a climate model
- **WHEN** a system with the constant `forcing.F` is driven by data that steps from 0 to 4 at time 10
- **THEN** the trajectory records `forcing.F` as 0 before time 10 and 4 from time 10

#### Scenario: A driven value outside its domain
- **WHEN** drive data sets the probability of staying in a two-state chain to 1.5 at time 3
- **THEN** a `ConstantError`, caught by `except ValidationError`, names the constant and the time 3

### Requirement: Prepare aligns the history and compiles once
`system.prepare(data=None)` SHALL convert and align the data, compile the drive and compare terms into the problem and
set the start values. Preparing again with other data and unchanged params SHALL NOT compile again.

#### Scenario: New data, same problem
- **WHEN** a prepared system is prepared again with other start values and other drive data of the same variables
- **THEN** the problem is compiled once, and each run follows its own data
