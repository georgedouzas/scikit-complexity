## RENAMED Requirements

- FROM: `### Requirement: Parameters are visible`
- TO: `### Requirement: Constants are visible`

- FROM: `### Requirement: Systems that train stream their loss and parameters`
- TO: `### Requirement: Systems that train stream their loss and constants`

## MODIFIED Requirements

### Requirement: Constants are visible
The Rerun observer SHALL log the value of each constant at the first logged frame and then at every logged frame
where the value differs from the one it last logged, so live changes appear next to their effects without rewriting
values that did not change.

#### Scenario: Parameter series
- **WHEN** a constant changes during a run
- **THEN** its logged series shows the new value from the frame after the change

#### Scenario: Constant parameter
- **WHEN** a constant keeps its value through a run of many logged frames
- **THEN** it is logged once, at the first logged frame

### Requirement: Systems get a default blueprint
`default_blueprint(system)` SHALL return a Rerun blueprint built from the views of the system's visuals, ordered with
the primary view first, which `primary_view(system)` returns, unless `primary` names another view. Its scalar views SHALL be grouped by element, its
constants left out unless asked for, its side panels collapsed, and its time panel following the latest frame.

#### Scenario: Blueprint of an ODE system
- **WHEN** the default blueprint of `LotkaVolterraSystem` is built
- **THEN** it holds one time series view with the prey and predator populations, no constant view, collapsed side
  panels, and a time panel that follows the latest frame

#### Scenario: Blueprint of a field system
- **WHEN** the default blueprint of `GrayScottSystem` is built
- **THEN** it holds one 2D spatial view per field state, `u` and `v`, side by side

#### Scenario: Primary view
- **WHEN** `primary_view` of `GrayScottSystem` and of `LotkaVolterraSystem` is asked for
- **THEN** it is the 2D view of a field state and the time series view of the populations, the first view of each
  default blueprint

#### Scenario: Primary view by name
- **WHEN** the default blueprint of `GrayScottSystem` is built with `primary='cells/v'`
- **THEN** its first view is the 2D view of the `v` field

#### Scenario: Parameters on request
- **WHEN** the default blueprint is built with `constants=True`
- **THEN** it also holds a time series view of the constants

### Requirement: Matrix-valued states are drawn as heat maps
`MatrixVisual`, chosen by the visual `('matrix', {})`, SHALL log a matrix-valued state or constant as an image colored by
value, one image per frame under `<path>/<variable>`, with a fixed color range when one is given and the range of the
frame otherwise.

#### Scenario: Recurrent weights
- **WHEN** the `ElmanNetworkSystem` system with 4 hidden units streams to Rerun
- **THEN** `net/recurrence/A` is a 4 by 4 image at every frame, and its pixels change between the first and the
  last frame

### Requirement: Systems that train stream their loss and constants
A system holding a gradient-step law SHALL stream the loss and metrics the law records as time series over epochs and
its trained matrices as heat maps. The first view of the default blueprint of `RerunObserver` SHALL be the time series
view of the loss and metrics, with the heat maps of the trained matrices next to it.

#### Scenario: First view of a system that trains
- **WHEN** the default blueprint of `ElmanNetworkSystem` is built
- **THEN** its first view is the time series view of `training/loss` and the metrics, with epochs on the time
  axis

#### Scenario: Default blueprint
- **WHEN** the default blueprint of `ElmanNetworkSystem` is built
- **THEN** it holds the loss view and one heat map view per trained matrix, and no view of the inner system's states
