## MODIFIED Requirements

### Requirement: Parameters are visible
The Rerun observer SHALL log the value of each parameter at the first logged frame and then at every logged frame
where the value differs from the one it last logged, so live changes appear next to their effects without rewriting
values that did not change.

#### Scenario: Parameter series
- **WHEN** a parameter changes during a run
- **THEN** its logged series shows the new value from the frame after the change

#### Scenario: Constant parameter
- **WHEN** a parameter keeps its value through a run of many logged frames
- **THEN** it is logged once, at the first logged frame
