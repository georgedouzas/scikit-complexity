## MODIFIED Requirements

### Requirement: Update schedules are chosen per rule
Local rules SHALL update synchronously by default, and SHALL support random sequential, random site, and checkerboard
schedules, chosen in the `schedules` of the solver, a dict keyed by the label of the law, with stochastic rules drawing
from the simulation's random stream.

#### Scenario: Synchronous by default
- **WHEN** a rule copies each cell's left neighbour
- **THEN** one synchronous step shifts the whole configuration by one cell

#### Scenario: Reproducible stochastic rule
- **WHEN** a forest fire runs twice with the same seed
- **THEN** both runs give identical lattices at every step

### Requirement: Update laws record events of activity
The `activities` of the solver, a dict keyed by the label of a `DynamicLaw` with an `update`, SHALL give the activity
of the law, an expression of the values of its member read at the end of every step and at the start of the run. The
run SHALL record every connected set of active member steps as one event under the label of the law, with its start
time, size, duration, area and profile, once no member of it is active.

#### Scenario: One fire through a full forest
- **WHEN** a `ForestFireSystem((10, 10), boundary='fixed', growth=0.0, lightning=0.0)` starts from trees on every site
  and one burning site in a corner
- **THEN** it records one `fire` event of size 100, duration 19, area 100 and profile `1, 2, ..., 10, 9, ..., 1`

#### Scenario: Two fires that never touch are two events
- **WHEN** a forest burns from two sites on opposite sides of an empty column
- **THEN** the run records two `fire` events whose sizes add up to the number of trees

#### Scenario: Unfinished events are left out
- **WHEN** a run ends while a site is still active
- **THEN** the event of that site is not among the events of the trajectory
