# Troubleshooting

Every error of `skcomplex.errors` appears below, with the shortest code that raises it, its message, what it means,
and the fix. Search for the name of the error a run raised. Each class is a subclass of
[SkcomplexError](#skcomplexerror), and most checks of a system raise a subclass of
[ValidationError](#validationerror).

`prepare` checks a whole system before it compiles and raises one error that lists every problem it found. Each line
of that message names the path of the component, the problem, a fix, and a short code in brackets, such as `[role]`. The
error takes the class of its problems when they share one, and is a `ValidationError` when they differ.

Each section runs on its own. Most use a population of hares that grows at the rate 0.55 a year, or the hare and
lynx model of the [build tutorial](build_a_custom_system/index.md) with the rates of Carpenter (2018).

## SkcomplexError

Every error of the library subclasses `SkcomplexError`, so one `except` clause catches them all. Here a solver for
maps meets a system of rates.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.engine.solvers import IterationSolver
from skcomplex.errors import SkcomplexError
from skcomplex.systems import System

hares = Element('hares', states={'x': 30.0})
births = Interaction(
    'births',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('hares.x').diff(s.get_value('time')), rate=0.55 * s.get_value('hares.x'))
    ],
)
system = System(components=[hares, births])
try:
    system.set_params(solver=IterationSolver()).prepare().simulate(horizon=20)
except SkcomplexError as error:
    name, message = type(error).__name__, str(error)
name, message
```

The error is a `TagError`, one of the subclasses below. Catch the root class where a program treats every error of
the library the same way, such as a sweep that logs failed runs and goes on. Catch a subclass where the fix depends on
the error. A few checks keep the errors of Python and scikit-learn, such as the `ValueError` of
`set_params` for an unknown name and the `KeyError` of `get_values` for a missing path.

## NotPreparedError

A system simulates only after `prepare` has checked and compiled it. A system that simulates before it is prepared
raises this error.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import NotPreparedError
from skcomplex.systems import System

hares = Element('hares', states={'x': 30.0})
births = Interaction(
    'births',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('hares.x').diff(s.get_value('time')), rate=0.55 * s.get_value('hares.x'))
    ],
)
system = System(components=[hares, births])
try:
    system.simulate(horizon=np.arange(3.0))
except NotPreparedError as error:
    message = str(error)
message, system.prepare().simulate(horizon=np.arange(3.0)).get_values('hares.x').round(1).tolist()
```

The message reads "The system 'system' must be prepared before it simulates. Call `prepare()` first." The fix calls
`prepare` first, and the hares then grow from 30.0 to 52.0 and 90.1 thousand. A system whose params change after
`prepare`, such as through `set_params`, raises the same error until it is prepared again.

## ValidationError

A value that its component or the run does not accept raises a `ValidationError`, the parent of most errors below.
Here the start data name the hares by the label of the build tutorial, while the system calls them `prey`.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import System


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=prey.diff(s.get_value('time')), rate=0.55 * prey - 0.028 * prey * predators),
        DynamicLaw(target=predators.diff(s.get_value('time')), rate=0.024 * prey * predators - 0.80 * predators),
    ]


system = System(
    components=[
        Element('prey', states={'x': 30.0}),
        Element('predators', states={'x': 4.0}),
        Interaction('hunting', laws=hunt),
    ],
).prepare()
try:
    system.prepare({'hares.x': 10.0}).simulate(horizon=np.arange(2.0))
except ValidationError as error:
    message = str(error)
message, system.prepare({'prey.x': 10.0}).simulate(horizon=np.arange(2.0)).get_values('prey.x').round(1).tolist()
```

The message says that the data variable `hares.x` matches no variable of the system. It lists the variables, such as
`prey.x` and `predators.x`, and shows how `bindings={'hares.x': (variable, role)}` maps the name to one of them. With
`prey.x` the run starts from 10.0 thousand hares and reaches 15.9 thousand after a year.

Data and the horizon raise a `ValidationError` with a message that names the fix in these cases.

- A data name that matches no variable of the system, as above. The fix is the path of the variable, or a binding.
- Start values in the data of `simulate`, such as `{'prey.x': 10.0}`. The data of `simulate` only drive the run, so
  start values go to `prepare`.
- A binding whose role is not one of `'drive'`, `'start'`, and `'compare'`.
- A run without a horizon, `simulate()`, of a system that is not static. Every such system runs to the horizon of the
  call, an end time such as `simulate(horizon=10)` or the frame times as an array.
- A frame time between two steps of a stepwise form, such as `horizon=[0.5, 1.0]` for a map. A map, an agent model,
  and a learning system step in whole times.
- A system that learns, with `learning='nudging'` or another way, from data with no history over time. The fix gives
  drive or compare data over `time` to `prepare`.
- Nudging of a form other than ordinary or stochastic differential equations, such as a map.

`System` takes no run settings, so `System(until=5)` raises a `TypeError`. The horizon goes to `simulate`.

## ContextError

Some objects prepare against an owner, such as a solver against the problem it advances. Prepared alone, without that
context, they raise this error.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import ContextError
from skcomplex.systems import System


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=prey.diff(s.get_value('time')), rate=0.55 * prey - 0.028 * prey * predators),
        DynamicLaw(target=predators.diff(s.get_value('time')), rate=0.024 * prey * predators - 0.80 * predators),
    ]


system = System(
    components=[
        Element('prey', states={'x': 30.0}),
        Element('predators', states={'x': 4.0}),
        Interaction('hunting', laws=hunt),
    ],
)
try:
    RungeKuttaSolver().prepare()
except ContextError as error:
    message = str(error)
rk4 = system.set_params(solver=RungeKuttaSolver()).prepare().simulate(horizon=np.arange(3.0))
message, rk4.get_values('prey.x').round(1).tolist()
```

The message reads "RungeKuttaSolver prepares on a compiled problem. Pass the problem to `prepare`." The fix gives the
solver to the system as its `solver`, and `prepare` of the system compiles the problem and prepares the solver on it.
The run gives 30.0, 46.4, and 68.5 thousand hares.

## AlgebraicStateError

An algebraic state has no derivative of its own. The equations of its system fix its value at every time, so a rate
law or an update on it has no meaning, and the compiler reports such a law with the code `algebraic-law` and this
error. It suggests a constraint for the value, which a system of plain elements writes as below.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.systems import System

hold = Interaction(
    'hold',
    laws=lambda s: [StaticLaw(constraint=s.get_value('level.x') == 2.0, over=s.get_value('level.x'))],
)
level = System(components=[Element('level', states={'x': 0.0}), hold]).prepare()
level.simulate(horizon=np.arange(2.0)).get_values('level.x').tolist()
```

The level holds 2.0, the value its equation gives.

## ConservationError

A run checks the invariants it is given at every frame, and a quantity that drifts further than its tolerance raises
this error. The Lotka and Volterra model keeps $V = b H - d \ln H + a L - r \ln L$ constant along every orbit, and
forward Euler drifts off it.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import ConservationError
from skcomplex.systems import System
from skcomplex.types import Observable


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=prey.diff(s.get_value('time')), rate=0.55 * prey - 0.028 * prey * predators),
        DynamicLaw(target=predators.diff(s.get_value('time')), rate=0.024 * prey * predators - 0.80 * predators),
    ]


def get_conserved(t, values):
    prey, predators = values['prey.x'], values['predators.x']
    return 0.024 * prey - 0.80 * np.log(prey) + 0.028 * predators - 0.55 * np.log(predators)


system = System(
    components=[
        Element('prey', states={'x': 30.0}),
        Element('predators', states={'x': 4.0}),
        Interaction('hunting', laws=hunt),
    ],
)
conserved = Observable('conserved', function=get_conserved)
try:
    system.set_params(
        solver=RungeKuttaSolver(method='euler', dt=0.1),
        observables=[conserved],
        invariants={'conserved': 1e-3},
    ).prepare().simulate(horizon=np.arange(21.0))
except ConservationError as error:
    message = str(error)
message
```

The message says that the invariant changed from -2.65142 to -2.64349 at frame 1, beyond its tolerance 0.001. The
fix is a smaller step, a solver of higher order such as `RungeKuttaSolver`, or the default solver, which keeps the
invariant within its tolerance.

## TensorShapeError

The operations on tensors read matrices and vectors of expressions. A value of another shape raises this error.

```python
from sage.all__sagemath_symbolics import SR, identity_matrix, var

from skcomplex.components.laws.utils import tensor_divergence
from skcomplex.errors import TensorShapeError

p = var('p')
try:
    tensor_divergence(p)
except TensorShapeError as error:
    message = str(error)
message, tensor_divergence(p * identity_matrix(SR, 2))
```

The message reads "tensor_divergence needs a square matrix, but got p, which has another shape." The fix passes the
pressure as the isotropic tensor $p I$, whose divergence is $(\partial_0 p, \partial_1 p)$, the gradient of $p$.

## TensorSymmetryError

A value that holds a symmetric tensor, `Annotated[object, Tensor('symmetric')]`, stores only its independent entries,
so its rate must have the same symmetry. Here a field of strain on a lattice takes an antisymmetric rate.

```python
from typing import Annotated

from sage.all__sagemath_symbolics import SR, matrix

from skcomplex.systems import Element
from skcomplex.types import Tensor
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.errors import TensorSymmetryError
from skcomplex.systems import System


class Strain(Element):
    def __init__(self, label, *, S: Annotated[object, Tensor('symmetric')] = 0.0, space=None):
        super().__init__(label, space=space)
        self.S = S


def twist(s):
    S = s.get_value('sheet.S')
    return [DynamicLaw(target=S, rate=matrix(SR, [[0, S[0, 0]], [-S[0, 0], 0]]))]


sheet = Strain('sheet', space=LatticeSpace((4, 4)))
try:
    System(components=[sheet, Interaction('twist', laws=twist)]).prepare()
except TensorSymmetryError as error:
    message = str(error)
message.split(' on the tensor state ')[-1]
```

The code is `tensor-symmetry`. The message says that the rate law on the tensor state `sheet.S` breaks its symmetry
`'symmetric'` at the entry `[1, 0]`. The fix writes the rate with the symmetry of the state, here with
`symmetric_part`.

```python continuation
from skcomplex.components.laws.utils import symmetric_part


def relax(s):
    S = s.get_value('sheet.S')
    return [DynamicLaw(target=S, rate=symmetric_part(matrix(SR, [[0, S[0, 0]], [-S[0, 0], 0]])) - S)]


system = System(components=[sheet, Interaction('relax', laws=relax)])
system.prepare().simulate(horizon=0.1).get_values('sheet.S').shape
```

The run records 11 frames of 16 sites with 3 independent entries each.

## ParamError

A param whose name or value the system cannot take raises this error when the system is prepared. A component of
your own raises it from its private method `_check`. The nilpotent automaton below empties a ring of cells in `n` steps,
and `n` is at least 2. A cell dies when its whole window holds ones, and at the left end of a run of ones.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.errors import ParamError
from skcomplex.systems import System


def get_next(*window, **settings):
    left, cell = window[:2]
    dies = np.all(np.stack(window) == 1, axis=0) | ((left == 0) & (cell == 1))
    return np.where(dies, 0.0, cell)


class NilpotentRule(Interaction):
    def __init__(self, label, *, target: str = 'cells', n=4):
        super().__init__(label)
        self.target = target
        self.n = n

    def _check(self):
        super()._check()
        if self.n < 2:
            error_msg = f'The nilpotency class of the automaton is at least 2, but it is {self.n}.'
            raise ParamError(error_msg)

    def _prepare(self, s):
        super()._prepare(s)
        window = Neighborhood('lattice', {'offsets': tuple((offset,) for offset in range(-1, self.n))})
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.alive'), update=get_next, update_params={'neighborhood': window}
            )
        ]


def get_ring(n):
    alive = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    return System(
        components=[Element('cells', states={'alive': alive}, space=LatticeSpace(8)), NilpotentRule('rule', n=n)],
    )


try:
    get_ring(n=1).prepare()
except ParamError as error:
    message = str(error)
message, get_ring(n=2).prepare().simulate(horizon=6).get_values('cells.alive')[-1].sum()
```

The message says "The nilpotency class of the automaton is at least 2, but it is 1." With `n=2` the ring is empty after
six steps. The gallery holds the [nilpotent
automaton](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/automata/plot_nilpotent_automaton.py)
as a system class. A `ParamError` is a `ValidationError`, so a handler of the parent catches it too. Drive data name the
constants of the built components by their path, and a wrong name raises the `ValidationError` above. `get_params` of a
system lists its params, and `names` of a trajectory lists the paths of the built components.

## ConstantShapeError

An array argument of an interaction is a constant when it is a vector, a square matrix of 2 or 3 rows, or an array
with one axis per role whose group has as many members, such as the coupling matrix of a group of oscillators. An
array that no group shapes, such as a matrix of four rows read by the laws of one element, raises this error.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.errors import ConstantShapeError
from skcomplex.systems import System


class Coupling(Interaction):
    def __init__(self, label, *, target: str = 'nodes', a=1.0):
        super().__init__(label)
        self.target = target
        self.a = a

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time')), rate=reduction(x, weights=s.get_value('a')) - x)]


coupling = Coupling('coupling', a=np.ones((4, 4)) / 4)
try:
    System(components=[Element('nodes', constants={'x': 1.0}), coupling]).prepare()
except ConstantShapeError as error:
    message = str(error)
message.splitlines()[-1]
```

The code is `constant-shape`. The message names `coupling.a` and its shape `(4, 4)`. The fix gives the element one
member per row and column, so the group of four nodes shapes the matrix.

```python continuation
nodes = Element('nodes', states={'x': [1.0, 2.0, 3.0, 4.0]}, constants={'n_members': 4})
System(components=[nodes, coupling]).prepare().form_
```

The system prepares as ordinary differential equations.

## LabelError

Every component of a system needs a label of its own, because roles, states, and constants are named by it. Two
elements called `hares` collide.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import LabelError
from skcomplex.systems import System

hares = Element('hares', constants={'x': 30.0})
twins = Element('hares', constants={'x': 4.0})
births = Interaction(
    'births',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('hares.x').diff(s.get_value('time')), rate=0.55 * s.get_value('hares.x'))
    ],
)
try:
    System(components=[hares, twins, births]).prepare()
except LabelError as error:
    message = str(error)
message
```

The message reads "Label 'hares' is used by more than one child of the root system." The fix renames the second
element, such as to `lynx`, with a label of letters, digits, and underscores.

## RoleError

A role of an interaction class names an element by its label. A typing error, or an element left out of the system,
leaves the role bound to nothing.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import RoleError
from skcomplex.systems import System


class Hunting(Interaction):
    def __init__(self, label, *, target: str = 'hares', source: str = 'lynx'):
        super().__init__(label)
        self.target = target
        self.source = source

    def _prepare(self, s):
        super()._prepare(s)
        prey, predators = s.get_value(f'{self.target}.x'), s.get_value(f'{self.source}.x')
        self.laws_ = [DynamicLaw(target=prey.diff(s.get_value('time')), rate=-0.028 * prey * predators)]


hares = Element('hares', constants={'x': 30.0})
hunting = Hunting('hunting')
try:
    System(components=[hares, hunting]).prepare()
except RoleError as error:
    message = str(error)
message.splitlines()[-1]
```

The code is `role`. The message says that hunting binds the role `source` to `lynx`, which is not an element of the
system. The fix adds the element `lynx`, or binds the role to a label the system holds. A one-off interaction that
reads a missing label, such as `s.get_value('lynx.x')`, raises a `LabelError` instead. A role reaches an element of a
nested system by a path such as `forest/foxes`.

## RoleElementError

A label argument or a path may name an element that exists but does not fit, because the element is of the wrong kind
or lacks a value the laws read. Here births change the value `n` of hares that carry `x`.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import RoleElementError
from skcomplex.systems import System

hares = Element('hares', constants={'x': 30.0})
wrong_state = Interaction(
    'births', laws=lambda s: [DynamicLaw(target=s.get_value('hares.n').diff(s.get_value('time')), rate=0.55)]
)
try:
    System(components=[hares, wrong_state]).prepare()
except RoleElementError as error:
    message = str(error)
message.splitlines()[-1]
```

The code is `role-element`. The message says that the laws of births read the path `hares.n`, but hares carries `x`.
The fix names the element and the value, and shows hares with it,
`Element('hares', states={'n': 0.0}, constants={'x': 30.0})`. Reading `s.get_value('hares.x')` instead also fixes it.
An element of the wrong kind gets a fix that names the kinds the label argument accepts. The page
[Check a system](check.md#a-value-the-element-does-not-have) shows the same error for a one-off interaction.

## TagError

The tags of a system say what it is, such as deterministic or stochastic, and what its time is. A solver, a backend,
an analysis, or an experiment whose tags do not fit the tags of a system raises this error, from the one check
`check_compatible`, which names both sides and what fits. Here an ensemble of runs, which compares runs that
draw different random numbers, meets a deterministic system.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import TagError
from skcomplex.experiments import ensemble
from skcomplex.systems import System

hares = Element('hares', states={'x': 30.0})
births = Interaction(
    'births',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('hares.x').diff(s.get_value('time')), rate=0.55 * s.get_value('hares.x'))
    ],
)
system = System(components=[hares, births])
try:
    ensemble(system, replicates=2, horizon=1)
except TagError as error:
    message = str(error)
message
```

The message says that `ensemble` does not fit the randomness deterministic of the system, since it takes the randomness
stochastic. Its runs repeat one another, so the fix runs it once with `simulate`, or adds a component that draws, such
as a noise law. `get_tags` of a system shows its tags. Laws whose kinds imply different times, such as a rate and an
update, raise an [IncompatibleLawsError](#incompatiblelawserror) instead.

## SpaceError

A space that cannot hold what it is asked to, a component that needs another kind of space, or a location outside its
space raises this error. Here agents start in a named region of a map, and the map has three dimensions where regions
need two.

```python
from shapely.geometry import box

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.errors import SpaceError
from skcomplex.systems import System


def age(agent, system):
    agent.age += 1


def run(extent):
    space = ContinuousSpace(extent=extent, regions={'park': box(0, 0, 2, 2)})
    agents = Element('agents', states={'age': 0}, constants={'region': 'park', 'n_members': 10}, space=space)
    aging = Interaction('aging', laws=lambda s: [DynamicLaw(target=s.get_value('agents'), update=age)])
    return System(components=[agents, aging], random_state=0).prepare().simulate(horizon=1)


try:
    run(extent=[10.0, 10.0, 10.0])
except SpaceError as error:
    message = str(error)
message, int(run(extent=[10.0, 10.0]).get_values('agents.n_members')[-1])
```

The message reads "The layers park in `regions` of ContinuousSpace 'space' hold regions of a map, and the space has
3 dimensions. Give the space 2 dimensions." The fix gives the space an extent of two dimensions, and the 10 agents
then start in the park.

## SpaceTooLargeError

A space that would hold more sites than its limit raises this error before it allocates them. A phase space raises its
subclass `PhaseSpaceTooLargeError`. In the gallery, the Cayley graph of a group raises it past 100000 sites, such as the
ball of radius eleven of the free group in the [free group
automaton](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/automata/plot_free_group_automaton.py).
Catching this error catches both. Here a phase space of fifty by fifty positions and 32 speeds is too large for its
limit.

```python
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.errors import SpaceTooLargeError

speeds = [('v', 32, -4.0, 4.0, False)]
try:
    PhaseSpace(LatticeSpace((50, 50)), speeds, limit=10_000).prepare()
except SpaceTooLargeError as error:
    message = str(error)
message, PhaseSpace(LatticeSpace((10, 10)), speeds, limit=10_000).prepare().size_
```

The message reads "PhaseSpace 'space' would take 80000 sites, above its limit of 10000." The fix uses fewer cells, here
a lattice of ten by ten with 3200 sites. For the ball of a group, the fix is a smaller radius or a finite quotient.

## PhaseSpaceTooLargeError

A phase space has one site per cell of its position lattice and of every class axis, such as a velocity, so its size
is the product of all of them. `limit` guards the memory.

```python
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.errors import PhaseSpaceTooLargeError

try:
    PhaseSpace(LatticeSpace((100, 100)), [('v', 64, -4.0, 4.0, False)], limit=100_000).prepare()
except PhaseSpaceTooLargeError as error:
    message = str(error)
message, PhaseSpace(LatticeSpace((10, 10)), [('v', 64, -4.0, 4.0, False)], limit=100_000).prepare().size_
```

The message reads "PhaseSpace 'space' would take 640000 sites, above its limit of 100000." The fix uses fewer cells,
here a lattice of ten by ten with 6400 sites, or a higher `limit` when the memory allows.

## UnregisteredLawError

Each law compiles to a mathematical form, such as an ordinary differential equation for the `rate` of a
[`DynamicLaw`](core_components/laws.md#dynamiclaw). A law object whose class the engine does not know raises this error
with the code `law-unregistered`. It appears only for a class derived from the internal terms of the library. The fix
states the law as a `DynamicLaw` or a [`StaticLaw`](core_components/laws.md#staticlaw), such as
`DynamicLaw(target=x.diff(s.get_value('time')), rate=0.55 * x)` with `x = s.get_value('hares.x')` for a growth at the rate $0.55 x$.

## IncompatibleLawsError

The laws of one system must compile to one mathematical form, and a law that holds what its form cannot run raises
this error. Here a rate draws a random number, which only update and renewal laws do.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw
from skcomplex.errors import IncompatibleLawsError
from skcomplex.systems import System


def grow(s):
    return [
        DynamicLaw(
            target=s.get_value('hares.x').diff(s.get_value('time')),
            rate=draw('kick', 'norm', loc=0.55, scale=0.1) * s.get_value('hares.x'),
        )
    ]


hares = Element('hares', states={'x': 30.0})
try:
    System(components=[hares, Interaction('births', laws=grow)]).prepare()
except IncompatibleLawsError as error:
    message = str(error)
message.splitlines()[-1]
```

The message says that the rate of births holds the random draw `norm_kick(0.55, 0.1)`. It suggests noises for Wiener
processes, jumps for random events, or renewals in continuous time. A system whose own laws mix kinds
that imply different times, such as a rate and an update, raises the same error with the code `laws-mixed`, and the fix
moves each kind into a nested system of its own, as the tutorial [Simulate](simulate.md#co-simulation) shows.

## OperatorTermError

A law on a state of a Hilbert space holds the generator of the state in its `rate` and its Lindblad terms as jumps
whose `change` is a collapse operator. A `noise`, an `update`, an `increment`, an event, or a classical rate on such a
state has no place in the operator form, so preparing raises this error with the code `operator-term`. Here a spin
gets a noise.

```python fixture:extra_physics_quantum
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.compile import OperatorCompiler
from skcomplex.errors import OperatorTermError
from skcomplex.systems import System


class SpinHalf:
    dimension, basis, display = 2, {'up': 0, 'down': 1}, 'z'
    operators = {'x': (np.array([[0, 0.5], [0.5, 0]]), True), 'z': (np.diag([0.5, -0.5]), True)}

    def _get_compiler(self):
        return OperatorCompiler()


spin = Element('spin', states={'psi': 'up'}, constants={'hilbert': SpinHalf()})
kick = Interaction(
    'kick', laws=lambda s: [DynamicLaw(target=s.get_value('spin.psi'), noise=0.1, label='kick')]
)
try:
    System(components=[spin, kick]).prepare()
except OperatorTermError as error:
    message = str(error)
'[operator-term]' in message
```

The message names the law `'kick'` and its field `noise`, which OperatorCompiler cannot compile. The fix writes the
evolution as a generator in `rate`, such as `DynamicLaw(rate=local_operator(s.get_value('atom.psi'), 'x'))`, with Lindblad jumps
such as `jumps={'decay': {'frequency': 0.5, 'change': local_operator(s.get_value('atom.psi'), 'minus')}}`, or moves the term to a
classical value.

## BackendError

A backend turns laws into numeric functions, and a law it cannot write raises this error. LAMMPS runs particles with
positions and velocities, so it cannot run two populations.

```python fixture:extra_physics_particles
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import LammpsSolver
from skcomplex.errors import BackendError
from skcomplex.systems import System


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=prey.diff(s.get_value('time')), rate=0.55 * prey - 0.028 * prey * predators),
        DynamicLaw(target=predators.diff(s.get_value('time')), rate=0.024 * prey * predators - 0.80 * predators),
    ]


system = System(
    components=[
        Element('prey', states={'x': 30.0}),
        Element('predators', states={'x': 4.0}),
        Interaction('hunting', laws=hunt),
    ],
)
try:
    system.set_params(solver=LammpsSolver()).prepare().simulate(horizon=[1.0])
except BackendError as error:
    message = str(error)
message
```

The message lists what the LAMMPS backend cannot run, such as the element `prey`, which declares no vector position
state of order 2. The fix leaves out `solver` and `backend`, so the tags choose a pair that runs the laws, or picks
one from the [solvers page](../../components/solvers.md) and the [backends page](../../components/backends.md).

## PipelineError

A run does not raise this error. The compiler of the library lowers a system through passes, each of which reads
some fields of the compilation and writes others. A pass that reads a field no pass writes, two passes that write one
field, or passes that read each other in a cycle raise it while the compiler orders them. It concerns those who add a
pass to the compiler, and the fix adds the pass that writes the field or splits the cycle.

## SolverError

A solver that fails to advance its problem raises this error, and a solver whose tags do not fit the system raises a
[TagError](#tagerror) instead. A spread that grows as the
square of its size reaches infinity at time 1, so no solver advances it beyond.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import SolverError
from skcomplex.systems import System

spread = Interaction(
    'spread',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('fire.x').diff(s.get_value('time')), rate=s.get_value('fire.x') ** 2)
    ],
)
system = System(components=[Element('fire', states={'x': 1.0}), spread])
try:
    system.prepare().simulate(horizon=2)
except SolverError as error:
    message = str(error)
message
```

The message reads "The LSODA integrator failed at t = 0.99999...: its step makes no progress or the state is not
finite. Check the system for a solution that blows up." A solver option that is invalid, such as a step that is not
positive in `RungeKuttaSolver(dt=-0.1)`, raises a `ValidationError`, not a `SolverError`, when the system is prepared. A
solver that fails to advance, such as an implicit solve with no solution near the last values, raises the same
class. A smaller step or a stiff solver fixes that case.

## InfeasibleError

A linear program with no feasible point raises this error when its law asks to raise. Two plants of 100 and 50 units
cannot meet a demand of 300.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.errors import InfeasibleError
from skcomplex.systems import System


def dispatch(s):
    coal, gas = s.get_value('grid.coal'), s.get_value('grid.gas')
    return [
        StaticLaw(objective=20 * coal + 50 * gas, over=[coal, gas]),
        StaticLaw(constraint=coal + gas == s.get_value('grid.demand'), over=coal),
        StaticLaw(constraint=coal <= 100, over=coal),
        StaticLaw(constraint=gas <= 50, over=gas),
        StaticLaw(constraint=coal >= 0, over=coal),
        StaticLaw(constraint=gas >= 0, over=gas),
    ]


def run(demand):
    grid = Element('grid', states={'coal': 0.0, 'gas': 0.0}, constants={'demand': demand})
    interaction = Interaction('dispatch', laws=dispatch)
    return System(components=[grid, interaction]).prepare().simulate(horizon=0.0)


try:
    run(demand=300.0)
except InfeasibleError as error:
    message = str(error)
message, run(demand=120.0).get_values('grid.gas').tolist()
```

The message says that the program of `grid` has no solution at time 0, names the demand constraint and the variables
`grid.coal` and `grid.gas`, and suggests `infeasible='zero'` or `infeasible='hold'`. The fix is a demand the plants can
meet, or one of those policies in the `objective_params` of the `StaticLaw`. A demand of 120 is met by 100 units of
coal, the cheaper fuel, and 20 of gas.

## HorizonError

A solver that draws its noise for the whole run in advance cannot advance beyond the horizon it drew it to. Walkers
with fractional noise drawn up to a horizon of 1 cannot run until 2.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.solvers import FractionalEulerMaruyamaSolver
from skcomplex.errors import HorizonError
from skcomplex.systems import System

noise = Interaction(
    'noise',
    laws=lambda s: [DynamicLaw(target=s.get_value('walkers.x'), noise=1.4, noise_params={'hurst': 0.3})],
)
walkers = System(
    components=[Element('walkers', states={'x': np.zeros(10)}, constants={'n_members': 10}), noise],
    solver=FractionalEulerMaruyamaSolver(dt=0.01, horizon=1.0),
)
try:
    walkers.prepare().simulate(horizon=np.arange(41) * 0.05)
except HorizonError as error:
    message = str(error)
message
```

The message reads "The fractional noise was drawn up to the horizon 1.0, but the run asked for t = 1.05. Give
FractionalEulerMaruyamaSolver a larger horizon." The fix leaves `horizon` out, so the run passes its end time as the
horizon, or gives a horizon of at least the end time.

## SimulationError

A simulation used in a state that does not allow an operation raises this error. A recorder holds no trajectory before
a run sends it frames.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.runtime import RecorderObserver
from skcomplex.errors import SimulationError
from skcomplex.systems import System

hares = Element('hares', states={'x': 30.0})
births = Interaction(
    'births',
    laws=lambda s: [
        DynamicLaw(target=s.get_value('hares.x').diff(s.get_value('time')), rate=0.55 * s.get_value('hares.x'))
    ],
)
growth = System(components=[hares, births]).prepare()
recorder = RecorderObserver()
try:
    recorder.trajectory_
except SimulationError as error:
    message = str(error)
growth.simulate(np.arange(3.0), observers=[recorder])
message, recorder.trajectory_.get_values('hares.x').round(1).tolist()
```

The message reads "The recorder has not received a problem. Run a simulation that observes it first." After the run
the recorder holds the frames 30.0, 52.0, and 90.1.

## CapacityError

The engine raises this error inside a run when a group of members fills the rows it holds, and catches it at once: it
doubles the rows, as a Python list grows, and goes on from the step where the group filled. A run never reports it.
Here a network of three nodes gains one node at every step, with no room to give in advance. The interaction binds
only the node it creates, so its jump fires once per step for the whole system.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import node
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System

nodes = Element('nodes', states={'k': 0.0}, space=NetworkSpace(nx.complete_graph(3)))
arrive = lambda s: [
    DynamicLaw(jumps={'arrive': {'probability': 1.0, 'change': {node(s.get_value('nodes', at='created')): 1}}})
]
growth = Interaction('growth', laws=arrive)
network = System(components=[nodes, growth], random_state=0).prepare()
network.simulate(horizon=3).get_network(-1).nodes.size
```

The network ends with 6 nodes after three steps.

## ExperimentError

An experiment that cannot run its tasks raises this error. A factory of systems must return a system, and one that
forgets to return it gives `None`.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import ExperimentError
from skcomplex.experiments import sweep
from skcomplex.systems import System


def build(r):
    births = Interaction(
        'births',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('hares.x').diff(s.get_value('time')), rate=r * s.get_value('hares.x'))
        ],
    )
    System(components=[Element('hares', constants={'x': 30.0}), births])


try:
    sweep(build, {'r': [0.45, 0.65]}, horizon=1)
except ExperimentError as error:
    message = str(error)
message
```

The message reads "The factory of an experiment returns a system, not NoneType." The fix adds `return` before the
system. An experiment also raises this error when its worker processes die, for example for lack of memory, and the
fix there is fewer workers or a smaller design.

## AnalysisError

An analysis that does not apply to its source raises this error. The equations of Lotka and Volterra have no closed
form, so the exact solution fails.

```python
from skcomplex.analysis import symbolic
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import AnalysisError
from skcomplex.systems import System


def hunt(s):
    prey, predators = s.get_value('prey.x'), s.get_value('predators.x')
    return [
        DynamicLaw(target=prey.diff(s.get_value('time')), rate=0.55 * prey - 0.028 * prey * predators),
        DynamicLaw(target=predators.diff(s.get_value('time')), rate=0.024 * prey * predators - 0.80 * predators),
    ]


system = System(
    components=[
        Element('prey', states={'x': 30.0}),
        Element('predators', states={'x': 4.0}),
        Interaction('hunting', laws=hunt),
    ],
)
try:
    symbolic(system, kind='solve')
except AnalysisError as error:
    message = str(error)
message
```

The message says that no closed form was found for `prey.x` and `predators.x`, and suggests simulating the system
instead. `applicable_analyses` lists the analyses that apply to a source, as the tutorial
[Analyse](analyse.md#how-an-analysis-works) shows.

## EnumerationLimitError

An exact enumeration that does not finish within its time limit raises this error. The elementary modes of a reaction
network, its smallest pathways at steady state, grow in number combinatorially. Here every pair of 14 species
exchanges matter in both directions.

```python fixture:extra_algebra
import networkx as nx
import numpy as np

from skcomplex.analysis import elementary_modes
from skcomplex.errors import EnumerationLimitError


def get_exchanges(size):
    arcs = list(nx.complete_graph(size, create_using=nx.DiGraph).edges)
    stoichiometry = np.zeros((size, len(arcs)))
    for column, (tail, head) in enumerate(arcs):
        stoichiometry[tail, column], stoichiometry[head, column] = -1, 1
    return stoichiometry


try:
    elementary_modes(get_exchanges(14), timeout=0.2)
except EnumerationLimitError as error:
    message = str(error)
message, elementary_modes(get_exchanges(3)).modes.shape
```

The message says that the enumeration over 182 variables did not finish within 0.2 s, and suggests closing exchanges
or enumerating a subnetwork. The fix is a smaller network, or a longer `timeout`. Three species give 5 modes over 6
exchanges: the three pairs that trade back and forth and the two cycles through all three.

## MissingExtraError

Some features need an optional extra, a group of libraries installed apart from the core: a solver such as
`LammpsSolver`, a backend such as `JaxBackend`, an analysis, an experiment, or a translator. A feature whose extra is
missing raises this error when it is prepared or run, with a message such as the one below.

```text
LammpsSolver needs the extra 'physics-particles'. Install it with `pip install 'scikit-complexity[physics-particles]'`.
```

The message names the feature and the extra and gives the command that installs it. The fix runs the command. The page
[Install](install.md#optional-extras) lists every extra with the features that need it.

