## MODIFIED Requirements

### Requirement: An unknown variant lists only the accepted values

When an argument of a component takes one of several named values, or a spec a subclass handles, an unknown value
SHALL raise a `ValidationError` that names the component, the argument, the value given, and the accepted names. The
message SHALL describe an accepted spec in words and SHALL NOT print the name of a base class.

#### Scenario: An unknown mode of a map interaction

- **WHEN** an `Interaction` whose `UpdateLaw` on a neighbourhood has `rule='add'` is prepared
- **THEN** the `ValidationError` names `'add'` and the accepted names `'table'`, `'totalistic'`, `'outer-totalistic'`, and `'linear'`, and its text holds no `BaseSpec`

### Requirement: Bad spaces raise library errors

A space SHALL check its arguments when it is prepared and raise a library error that names the space and the
argument at fault. No raw `IndexError`, `KeyError`, `ValueError`, or NumPy error SHALL escape from preparing a space or
from reading its neighbours.

#### Scenario: Mesh points of the wrong shape

- **WHEN** a `CellComplexSpace(points=p, cells=t)` is prepared with points that are not two or three rows of coordinates
- **THEN** a `ValidationError` names `points` and the shape it expects

#### Scenario: Mesh cells that name a missing point

- **WHEN** a `CellComplexSpace(points=p, cells=t)` is prepared with a cell index at or beyond the number of points, or with an empty or one-dimensional array of cells
- **THEN** a `ValidationError` names `cells` and says what is wrong

#### Scenario: A neighbourhood names a missing layer

- **WHEN** an adjacency neighbourhood names the layer `'work'` of a network space that has no such layer and the system is simulated
- **THEN** a `SpaceError` says that the network has no layer `'work'` and lists its layers
