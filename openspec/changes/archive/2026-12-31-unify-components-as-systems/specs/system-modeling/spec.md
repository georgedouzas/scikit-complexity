## MODIFIED Requirements

### Requirement: Elements declare typed state and constants
An element SHALL take its states and its constants as two arguments, `states` and `constants`, or as constructor
arguments that its class annotates, and its constructor SHALL store them unmodified. A state SHALL have a trajectory
that starts from its start value, and a constant SHALL keep one value through a run. The domain of a value SHALL come
from its Python type hint or its value, and a constraint SHALL be written as the allowed values in `Annotated`.

#### Scenario: Element stores its arguments
- **WHEN** a user creates `Element('ball', states={'x': 10.0}, constants={'m': 1.0})`
- **THEN** `get_states()` names `x` and `get_declarations()` names `x` as a state and `m` as a constant, before any
  system prepares it

#### Scenario: Invalid value is rejected at compile time
- **WHEN** a system contains an element whose positive constant is set to a negative number and it is prepared
- **THEN** a named validation error is raised that names the element, the variable, and the domain

#### Scenario: Velocity as a derivative
- **WHEN** a ball with the state `x` falls under an interaction whose law changes `get_value('ball.x', order=2)`
- **THEN** a run moves `x` with the acceleration `-g`, and the trajectory holds `ball.x` and `ball.x'`

#### Scenario: A law changes a constant
- **WHEN** an interaction's law changes `get_value('ball.m')`, which the element gives in `constants`
- **THEN** `prepare` raises `ParamError` that names the law, `ball.m`, and the fix of moving `m` into `states`

### Requirement: Groups have a fixed or variable size and live on parts of the space
A group SHALL hold identical members as arrays, and the reserved value `n_members` SHALL give their number: a constant
for a fixed group, a state for a group whose laws add and remove members, and the number of sites of its space when it
is not given. Elsewhere a list is a vector value. With a `space` that is a view of cells, such as `network.get_cells('edges')`, the group SHALL hold one
member per cell, and validation SHALL report a view of cells that its space does not have.

#### Scenario: Births and deaths
- **WHEN** a group with the state `n_members` of 10 has a rule that duplicates a member with probability one each step
- **THEN** the trajectory value `<label>.n_members` is 20, 40, and 80 after one, two, and three steps

#### Scenario: Number from the sites
- **WHEN** an element on a lattice of five sites gives the states `{'u': [0, 1, 2, 3, 4]}` and no `n_members`
- **THEN** it has 5 members, and a value whose length is not `n_members` raises an error that names the value and both
  numbers

#### Scenario: State on edges
- **WHEN** a group of weights has the space `network.get_cells('edges')` of a network with 30 edges
- **THEN** it has 30 members, one per edge in the order of the graph's edges

#### Scenario: Edges outside a network
- **WHEN** a group asks a lattice space for `get_cells('edges')`
- **THEN** validation reports that a view of edges needs a network space

## ADDED Requirements

### Requirement: Laws name the components they act on
A law SHALL name every value it reads or changes by path, so the components it acts on are those its paths name. A
class that reuses its laws SHALL take the label of each component as a plain constructor argument, a string or a
sequence of strings for a variadic one, and build its paths from it, with no annotation that marks it. The library
SHALL find such an argument from the paths its laws read, so `get_requirements()` names the values each one reads. An
unknown path SHALL raise a named error.

#### Scenario: Path to an unknown element
- **WHEN** a system holds an interaction whose law reads `get_value('stone.x')` and no component in reach is `stone`
- **THEN** compiling raises a named error that names the interaction, the law, and the path

#### Scenario: Rebinding a class
- **WHEN** a `Gravity` class takes `body: str = 'ball'`, and a user calls `set_params(gravity__body='stone')`
- **THEN** the next run moves `stone.x` and leaves `ball.x` at its start value

#### Scenario: Requirements read from the paths
- **WHEN** a `Gravity` class takes `body: str = 'ball'` and its law reads `get_value(f'{self.body}.x', order=2)`
- **THEN** `get_requirements().roles['body']['states']` is `('x',)`, and `Role` is not in `skcomplex.types`

#### Scenario: Member past the end
- **WHEN** a law reads `get_value('nodes.x', member=12)` and the group `nodes` has 10 members
- **THEN** compiling raises a named error that names the law, the path, the member, and the group size

### Requirement: Interactions run over the cells of their space
An interaction SHALL take the cells its laws run over as its `space`, a view of cells or a `Neighborhood`, and its laws
SHALL read the members of a cell with `get_value(path, at=position)`. A partition view SHALL be drawn again at every
step. A constant per member of a group SHALL be a `PerMember(group, value)` entry of `constants`. No interaction class
SHALL exist only to fix a binding.

#### Scenario: Neighbour coupling
- **WHEN** an interaction takes the space `lattice.get_cells('neighborhoods')` of a lattice element `field` and its law
  reads `get_value('field.u', at='members')`
- **THEN** its laws run once per site, with the sites around it

#### Scenario: Pairs within a cutoff
- **WHEN** an interaction takes the space `Neighborhood('radius', {'radius': 2.5})` and its law reads
  `get_value('gas.x', at='first')` and `get_value('gas.x', at='second')`
- **THEN** its laws run once per pair of members of `gas` closer than 2.5

#### Scenario: Laws along a layer
- **WHEN** an interaction takes the space `network.get_cells('edges', layer='contacts')` and reads
  `get_value('people.i', at='source')`
- **THEN** its laws run once per edge of the layer `contacts`, reading the member at the source of each edge

#### Scenario: Hyperedges need a network that has them
- **WHEN** an interaction takes the space `lattice.get_cells('hyperedges')`
- **THEN** preparing reports that the view needs a network space with hyperedges

#### Scenario: Partition drawn each step
- **WHEN** an interaction takes the space `space.get_cells('partition', size=3)` over 12 voters
- **THEN** its laws run once per member of 4 groups of 3 at every step, and the groups of two steps differ

#### Scenario: Constant per member
- **WHEN** an interaction takes `constants={'e': PerMember('consumers', [0.1, 0.2, 0.3])}` over a group of 3 members
- **THEN** each member's law reads its own value of `e` as `get_value('e')`

### Requirement: Laws are functions of the system view
The `laws` of a component SHALL be a function that takes the system view and returns the laws, and
`system.get_value(path, *, order, lag, member, offset, at)` SHALL return the real value of the place the law runs in,
with the path `<component>.<value>`, a value of the component that holds the law, or `time`. A path SHALL resolve in
the innermost system that holds the law, then outwards.

#### Scenario: The falling ball
- **WHEN** an interaction `gravity` with the constant `g = 9.81` holds the laws `lambda system:
  [DynamicLaw(target=system.get_value('ball.x', order=2), rate=-system.get_value('gravity.g'))]` and the ball starts at
  rest at 10
- **THEN** after one second the ball is at 5.095

#### Scenario: Vector algebra while building laws
- **WHEN** a law function computes `gap = system.get_value('a.x') - system.get_value('b.x')` for two particles in a
  space of dimension 3 and divides by `gap.norm() ** 3`
- **THEN** `gap` is a vector of 3 components, and the law compiles to the inverse square attraction

#### Scenario: Time in a law
- **WHEN** a contact rate is `get_value('flu.beta') * (1 + cos(get_value('time')))`
- **THEN** the rate at time 0 is twice `beta`

#### Scenario: Helpers read values
- **WHEN** a law reads `mean(get_value('gas.x'))` and `laplacian(get_value('field.u'))`
- **THEN** they compile to the same terms as the namespace form they replace

#### Scenario: Nested system reads its own components
- **WHEN** a nested system `module` holds `rabbits` and a law that reads `get_value('rabbits.n')`, and the outer system
  holds another `rabbits`
- **THEN** the law reads `module/rabbits.n`

### Requirement: Elements and interactions hold any law
An element and an interaction SHALL each hold laws that read and change any value in reach, with no restriction by the
named use that holds them.

#### Scenario: Radioactive decay
- **WHEN** `Element('atoms', states={'n': 1000.0}, constants={'k': 0.1}, laws=decay)` runs alone for 10 time units,
  where `decay` returns `DynamicLaw(target=system.get_value('n', order=1), rate=-system.get_value('k') *
  system.get_value('n'))`
- **THEN** `atoms.n` ends near 367.9

#### Scenario: An element reads its surroundings
- **WHEN** an element `plant` holds a law whose rate of `get_value('plant.size')` reads `get_value('weather.light')`
- **THEN** preparing accepts it, and the plant grows faster in the frames where the light is higher
### Requirement: Interactions hold states of their own
An interaction SHALL hold states, with one value per cell when its space is a view of cells, and the trajectory SHALL
list them as `<interaction>.<state>`.

#### Scenario: Synapse strength
- **WHEN** an interaction on the edges of a network holds the state `w` and a law that raises `w` by the product of the
  activities at the two ends
- **THEN** the trajectory holds one `w` per edge, and edges between active ends grow

### Requirement: Components compose by kind
An element SHALL take components that are elements, and an interaction components that are interactions, and each
composite SHALL keep its kind wherever a component of that kind is expected. A path SHALL reach a value inside a
composite through its labels, and a law inside a composite SHALL resolve a short path in the composite, then outwards.

#### Scenario: A molecule
- **WHEN** `Element('water', components=[o, h1, h2])` holds three atom elements and a class takes `body: str` set to
  `water`
- **THEN** the class accepts `water` as an element, and `get_value('water.h1.x')` reads the position of `h1`

#### Scenario: A force field
- **WHEN** `Interaction('force_field', constants={'cutoff': 1.2}, components=[bonds, lennard_jones])` holds two
  interactions and `lennard_jones` reads `get_value('cutoff')`
- **THEN** the law reads `force_field.cutoff`

#### Scenario: Mixed kinds
- **WHEN** an element is given an interaction as a component
- **THEN** checking raises a named error that names both and says that a system holds components of both kinds

### Requirement: An interaction belongs to its participants
The participants of an interaction SHALL be the components that its laws name outside itself, listed after preparing
as `participants_`. An interaction SHALL end when one of its participants is removed during a run, and an instance of
an interaction per cell SHALL end with a member at its ends, while an element SHALL never end because another component
is removed.

#### Scenario: Participants from the paths
- **WHEN** an interaction `predation` reads `get_value('rabbits.n')` and changes `get_value('foxes.n')`
- **THEN** after preparing, `predation.participants_` is `('foxes', 'rabbits')`

#### Scenario: A contact ends with a person
- **WHEN** a contact interaction runs over the edges of a network of people, and a jump removes one person
- **THEN** the contacts at the edges of that person end in the same step, and the other contacts go on

#### Scenario: An element outlives what it reads
- **WHEN** a voter element reads the opinions of its neighbours and one neighbour is removed
- **THEN** the voter goes on and reads the neighbours that remain

#### Scenario: A field with no participants
- **WHEN** an interaction holds constants and no law that names another component
- **THEN** its `participants_` is empty, and it never ends during a run
### Requirement: Every law of today has a value form
Every gallery law SHALL be written as a function of the system view, and the migration script SHALL report no law it
cannot express.

#### Scenario: Migration report
- **WHEN** the migration script runs over the gallery before the change is archived
- **THEN** it reports no law that it cannot express with `get_value`

## REMOVED Requirements

### Requirement: Adaptive constants change under laws
**Reason**: A constant keeps one value through a run, and a value that a law changes is a state that the user declares.
**Migration**: Move the value from `constants` to `states`. A control input that a feedback law updates is a state.

### Requirement: Interactions bind elements through roles
**Reason**: Laws name the components they act on by path, so the dictionary of roles is a second place for the same
fact. **Migration**: Read `system.get_value('<label>.<value>')` in the law function, or take the label as a plain
constructor argument. See "Laws name the components they act on".

### Requirement: Interactions bind roles with an arity and a binding
**Reason**: The cells a law runs over are a view of the space, and the members of a cell are positions of `get_value`,
so `among`, `along`, `along_params`, and `within` leave the interaction. Interactions may hold states of their own.
**Migration**: Give the interaction `space=network.get_cells(...)` or a `Neighborhood`, and read the members with
`get_value(path, at=position)`. See "Interactions run over the cells of their space".
