# Extend the library

Elements, interactions, laws, and other components of your own extend the library without changing it. A component of
your own is a subclass of a class of the core, so the checks and the laws of its parent keep working. The
[package layout](#package-layout) shows where every class lives.

## Extending the general classes

A general class names a mathematical operation, and a subclass names what it means in your field. The subclass
overrides hooks, the private methods that a class reads to let a subclass change one step.

### Roles and constants

An interaction of your field names its roles and constants in its own `__init__`, and its `_prepare` sets its laws
from them. An argument typed `Role` is a [role](glossary.md#role), and every other argument is a constant of the
interaction. The example fills a tank through a role `stock` at the rate `q`.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Inflow(Interaction):
    def __init__(self, label, *, stock: Role, q=1.0):
        super().__init__(label)
        self.stock = stock
        self.q = q

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.stock}.level').diff(s.get_value('time')), rate=s.get_value('q'))
        ]


inflow = System(components=[Element('tank', states={'level': 1.0}), Inflow('fill', stock='tank')])
round(float(inflow.prepare().simulate(horizon=np.arange(11) * 0.1).get_values('tank.level')[-1]), 3)
```

The level rises from 1.0 to 2.0 in one unit of time. The laws read the stock by the path `f'{self.stock}.level'` and the
constant as `s.get_value('q')`, so `get_params` and `set_params` name the param `fill__q` in the system. A subclass of
an interaction renames nothing: it keeps the arguments of its parent and adds its own.

A one-off `Interaction` takes the same constant in `constants`, as scikit-learn's `FunctionTransformer` takes `kw_args`.
Its laws read it as `s.get_value('q')`, and the system names it `fill__q` too, so the class and the one-off interaction
are interchangeable.

```python continuation
fill = Interaction(
    'fill',
    constants={'q': 1.0},
    laws=lambda s: [DynamicLaw(target=s.get_value('tank.level').diff(s.get_value('time')), rate=s.get_value('q'))],
)
one_off = System(components=[Element('tank', states={'level': 1.0}), fill])
levels = one_off.prepare().simulate(horizon=np.arange(11) * 0.1).get_values('tank.level')
one_off.get_params()['fill__q'], round(float(levels[-1]), 3)
```

### Variants

A general binding or law comes in variants, each given as a named value, a frozen dataclass, or a function.

| Argument | Variants |
| --- | --- |
| `kind` of a `CellSpace` | `'edges'`, `'hyperedges'`, `'pairs'`, `'partition'`, or `'neighborhoods'`, with the layer of the edges and the size of the hyperedges or groups in `params` |
| `schedules` of a `LatticeSolver` | `'synchronous'`, `'random-sequential'`, `'random-site'`, `'checkerboard'`, or `'colored'` for each local update |
| `metric` of a `Neighborhood` of the kind `'radius'` | A distance, such as `'chebyshev'` or `'manhattan'` |
| The pairing of `pairs` | `'random'`, `'partners'`, or a function that returns the pairs |

Every other value raises an error that lists what the argument takes.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.solvers import LatticeSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import System

try:
    flip = Interaction(
        'flip',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('cells.x'),
                update=lambda x, **kwargs: 1 - x,
                update_params={'neighborhood': Neighborhood('radius', {'radius': 1})},
                label='flip',
            )
        ],
    )
    cells = Element('cells', constants={'x': 0}, space=LatticeSpace(5))
    System(components=[cells, flip], solver=LatticeSolver(schedules={'flip': 'often'})).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message names the unknown schedule `'often'` and lists the five schedules a local update takes.

### Roles of one kind of value

A role can accept only elements of one kind. A word after the role in `Annotated`, such as `'boolean'`, states what
the role accepts, and `prepare` checks it before any run. Here a flip of bits is bound to a group of real values.

```python
from typing import Annotated

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import RoleElementError
from skcomplex.systems import System
from skcomplex.types import Role


class BitFlip(Interaction):
    def __init__(self, label, *, target: Annotated[Role, 'boolean']):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.target}.bit'), update=1 - s.get_value(f'{self.target}.bit'))
        ]


flip = BitFlip('flip', target='bits')
try:
    System(components=[Element('bits', states={'bit': 0.0}, constants={'n_members': 2}), flip]).prepare()
except RoleElementError as error:
    message = str(error)
message
```

The message says that the role `target` of `flip` accepts the domain `boolean`, but the element `bits` has the state
`bit` of the domain `real`. The fix is a Boolean value, such as `states={'bit': False}`.

### Partners and settlement

A law of the whole system, `DynamicLaw(target=s, update=serve)`, says whom an agent pairs with and how both partners
settle the amount. Its update function reads the agents of two groups with `system.get_agents`, pairs them with `pairs`
of `skcomplex.components.laws.utils`, and settles every pair. In the example, three eaters buy a meal of 2 units
from one of two providers, each agent a member of a group in a
[`ContinuousSpace`](core_components/spaces.md#continuousspace) of 10 by 10.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import pairs
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.systems import System
from skcomplex.types import Role


class Meal(Interaction):
    def __init__(self, label, *, eaters: Role = 'eaters', providers: Role = 'providers', amount=2.0):
        super().__init__(label)
        self.eaters = eaters
        self.providers = providers
        self.amount = amount

    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [DynamicLaw(target=s, update=self.serve)]

    def serve(self, system):
        eaters, providers = system.get_agents('eaters'), system.get_agents('providers')
        for eater, provider in pairs(
            eaters, providers, system.random_state, 'partners', candidates=1.0, fallback='nearest'
        ):
            eater.level += self.amount
            provider.sold += 1.0


space = ContinuousSpace(extent=(10.0, 10.0))
eaters = Element('eaters', states={'level': 0.0, 'sold': 0.0}, constants={'n_members': 3}, space=space)
providers = Element('providers', states={'level': 0.0, 'sold': 0.0}, constants={'n_members': 2}, space=space)
system = System(components=[eaters, providers, Meal('meal')], random_state=0)
trajectory = system.prepare().simulate(horizon=1)
trajectory.get_agents('eaters', 1).values['level'].tolist()
```

Each of the three eaters holds 2.0 after one step. The pairing `'partners'` takes the keywords `candidates`, `choice`,
`fallback`, `capacity`, and `score`, which say whom an agent pairs with. The candidates are `'all'`, `'neighbors'`,
`'cell'`, `'local'` for both of these, a distance, or the name of a value that holds a distance per agent, so the
pairing works in continuous space too. The choice is `'uniform'`, `'score'`, `'nearest'`, or `'all'`, and the fallback
`'nearest'` takes the nearest partner when no one is within reach.

Here the candidates lie within a distance of 1.0, and the fallback pairs an eater with its nearest provider when none
does. The update function settles each pair in plain Python, so both partners change in one place, the eater by the
amount and the provider by one sale.

### Agent states that hold objects

An agent can hold a value of any object, such as a tuple of orders. Each queue below keeps its last two orders, and a
`DynamicLaw` whose target is the element and whose update is a function of one agent and the system appends the
current time to them at each step.

```python
import numpy as np

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


class QueueElement(Element):
    def __init__(self, label, *, orders: object = (), n_members=None):
        super().__init__(label)
        self.n_members = n_members
        self.orders = orders


def record(agent, system):
    agent.orders = (*agent.orders, int(system.time))[-2:]


starts = np.empty(2, dtype=object)
starts[:] = [(), (7,)]
queues = QueueElement('queues', orders=starts, n_members=2)
ordering = Interaction(
    'ordering', laws=lambda s: [DynamicLaw(target=s.get_value('queues'), update=record)]
)
trajectory = System(components=[queues, ordering], random_state=0).prepare().simulate(horizon=1)
trajectory.get_agents('queues', 1).values['orders'].tolist()
```

After one step the first queue holds `(1,)` and the second `(7, 1)`. A value typed `object` holds any hashable value,
such as a tuple, a string, or a frozen set, one per agent in an array of objects. A snapshot keeps one object per agent
in a one-dimensional array, a composition counts the agents by value, and a history keeps any value. An analysis that
needs numbers names the value and refuses it. Symbolic systems hold numbers only, in the vectors of their solvers.

### What a value means

Analyses read what a value means from where it lives and how it is typed, not from its name alone. A value named after
an axis of the space of its element, such as `x` and `y` on a continuous space, is a position, and its first
derivative `x'` is the velocity. A value typed `Annotated[float, Period(2 * pi)]` is an angle, read as a phase, or as a
heading when its element has a position. The scalar values of any other element of many members count as series, one
per member, and a displacement refuses them, since they are not positions. An element whose members are added or
removed has no fixed members, so its values are series only when named, with NaN in the rows that hold no member. In a
continuous space, the boundary acts on the positions, and neighbourhoods measure distances from them.

### Checking arguments

The constructor of a new component only stores its arguments, so a component with a bad argument is built without error.
Preparing it, alone or within its system, raises the error. The check goes in the private hook `_check`, which begins
with `super()._check()` and which `prepare` calls before `_prepare`. The base of the components checks the label and the
allowed values first, and then the component checks its own arguments, naming itself and the argument, before `_prepare`
sets any attribute that ends in `_`. Solvers, backends, and observers check their options in the same hook, and they
also write `_apply`, the hook their public `apply(inputs, final=False)` calls to act on one input, as `prepare` calls
`_prepare`. A solver with several schemes takes the scheme as `method` and the arguments of the scheme as
`method_params`, such as `RungeKuttaSolver(method='ssprk', method_params={'order': 2})`, and lists every method with the
defaults of its arguments in the private class attribute `_methods`, which the base solver checks.

```python
from skcomplex.systems import Element
from skcomplex.errors import ValidationError


class TankElement(Element):
    def __init__(self, label, level=1.0, capacity=10.0):
        super().__init__(label)
        self.level = level
        self.capacity = capacity

    def _check(self):
        super()._check()
        if self.capacity <= 0:
            error_msg = f'The capacity of TankElement {self.label!r} is {self.capacity}. Give a positive capacity.'
            raise ValidationError(error_msg)

    def _prepare(self, s=None):
        super()._prepare(s)
        self.free_ = self.capacity - self.level


tank = TankElement('tank', capacity=-1.0)
try:
    tank.prepare()
except ValidationError as error:
    message = str(error)
message, hasattr(tank, 'free_'), TankElement('tank').prepare().free_
```

The message reads "The capacity of TankElement 'tank' is -1.0. Give a positive capacity." The failed tank sets no
`free_`, and a tank with the default capacity of 10 and level of 1 has 9.0 free. The fix is a positive capacity.

A value such as `MatrixGroup` is a plain frozen dataclass, not an estimator, so it has neither `prepare` nor `apply`.
The component that reads it checks it, through the private method `_check` of the value when it has one. The states,
constants, and roles a component declares are read as plain dicts, the `Declaration` of `skcomplex.types`, through
`get_declarations`, and their values through `get_params`.

## Package layout

The package `skcomplex` is the general library: what a system is, how it runs, and how you analyse it and experiment
with it. It holds no system of a field. Those are scripts of the gallery, under `docs/examples` of the repository.

```python
from skcomplex.base import BaseConfig
from skcomplex.components.base import BaseComponent
from skcomplex.systems import Element
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.systems import BaseSystem, System

[issubclass(cls, BaseComponent) for cls in (Element, BaseSystem, System)], issubclass(RungeKuttaSolver, BaseConfig)
```

All four checks hold. Every component, an element, an interaction, a law, and a system, derives from
`BaseComponent`, which gives params, cloning, tags, and `prepare`. The engine that runs them, such as a solver,
derives from `BaseConfig`, which adds `apply`. A system is prepared and simulated by its own methods, and the
analyses and the experiments, calibration among them, are functions of these estimators.

The packages are layered, so that each imports only the packages below it. From top to bottom:

1. `skcomplex.experiments` runs many simulations.
2. `skcomplex.analysis` measures systems, trajectories, and data.
3. `skcomplex.systems` holds `BaseSystem` and `System`.
4. `skcomplex.engine` runs systems.
5. `skcomplex.components` defines what a system is made of, with the frozen values its classes read.
6. `skcomplex.base` holds `BaseConfig`.
7. `skcomplex.types`, `skcomplex.extras`, `skcomplex.enums`, and `skcomplex.errors` hold the types, the optional
   extras, the kinds, and the errors.

The library never imports the gallery. Tests of the import contracts enforce the layering.

### Where a new component goes

One ordered test, the placement rule, decides where any component goes, and `openspec/scripts/check_conventions.py`
checks it mechanically.

1. A structural base, such as a `Base` class, `Element`, `Interaction`, `System`, a space, or a neighbourhood, goes to
   the core, which is the package `skcomplex`.
2. A law kind, an operator generated from one function, such as `laplacian` or `relax`, and numerics the engine handles
   by type, through a compile pass, a kernel, a solver, a backend lowering, or an analysis, go to the core. They are
   named by their mathematics and must be cross-domain in principle. The engine keys only on the law kinds of the two
   laws and never names a class of the gallery.
3. Every other component is a recipe, written with core components, and a law of one field is first written as a
   recipe of the law kinds and the core operators. Its users place it. Several fields:
   `docs/examples/shared/general/<concept>`. One field with several systems: `docs/examples/shared/<field>/<family>`.
   One system: the gallery script of that system. A field with its own term names it, and `general` uses neutral names.
4. A recipe that needs something the core cannot express reveals a missing core primitive, which enters by step 2.
   Numerics that serve one field alone, such as the Lindblad equation or rewriting, come as a solver or a compiler
   built on the public engine bases, in the shared code of that field, and its elements name it.
5. The core never imports the gallery.

Analyses follow the rule by their users too. An analysis that measures what systems of several fields share goes to
`skcomplex.analysis`, and an analysis of one field goes to `docs/examples/shared/<field>/<family>`.

One example for each step follows.

1. [`Interaction`](core_components/interactions.md#interaction) reads values by path and runs over the sites, pairs
   within a neighbourhood, or the edges of a network, and `System` holds the components of a system, so both are
   structural bases of the core.
2. The cells `CellSpace(kind='partition')` of [`Interaction`](core_components/interactions.md#random-groups) stay in
   the core, since a compile pass lowers them to kernels over random groups redrawn every step. Their name is the
   mathematics they do, and economics and social science both form groups.
3. 
   [`MovementInteraction`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#movementinteraction)
   returns update laws of agents, which the core already runs, and systems of several fields use it, so it lives in
   `docs/examples/shared/general/agents`. The toppling of a sandpile serves several systems of physics only, so it lives
   in `docs/examples/shared/physics` under the physics name `TopplingInteraction`. The satisfiability of logical
   constraints serves one system, so `SatisfiabilityInteraction` lives in the script of the perceptron that uses it.
4. The satisfiability once had a check of its own in the compiler, which is engine support inside a recipe. The check
   that a role accepts only Boolean states is a primitive of the core, `Annotated[Role, 'boolean']`, so the recipe
   declares its role with it and the compiler keeps no code for the class.
5. The experiment `identify` of the core returns a `System` of core components, never a class of
   the gallery, so the library runs without it.

### The root modules

Every package of the core shares the root modules.

| Module | What it holds |
| --- | --- |
| `skcomplex.base` | `BaseConfig`, the base of every engine class |
| `skcomplex.errors` | The errors and warnings |
| `skcomplex.types` | The types that every layer reads, and the values users write |
| `skcomplex.enums` | The kinds that every layer reads |

`BaseConfig`, the base of a solver or a backend, stores the arguments of a class under their own names, as scikit-learn
does, so `get_params`, `set_params`, and `clone` work on it, and it gives the public methods `prepare` and `apply`.
`skcomplex.errors` holds errors such as `ValidationError`, `RoleError`, and `SolverError`. `skcomplex.types` holds
types such as arrays, functions, and keys, and values such as `Observable` and `MatrixGroup`. `skcomplex.enums` holds
kinds such as `DataKind`, `FormKind`, and `ElementKind`. The frozen values that declare, record, or hold
what the classes read derive from no base, and each lives beside the class that reads it, such as `Entry` beside the
problems of the engine.

### The core

The modules of `skcomplex.components` define what a system is and nothing about how it runs. The table lists them in
their import order, so a module imports only the modules above it.

| Module | What it holds |
| --- | --- |
| `types` | The types of the components, and `RequirementsResult`, what `get_requirements()` of an interaction returns |
| `base` | `BaseComponent`, the base of every component of a system, which gives params, cloning, `get_tags`, and `prepare`, and no `apply` |
| `spaces` | The continuous, lattice, network, cell complex, and phase spaces, and their neighbourhoods |
| `laws` | The two laws `DynamicLaw` and `StaticLaw`, the internal terms they lower into in `laws.terms`, and what laws are written with besides Sage in `laws.utils` |
| `elements`, `interactions` | `Element`, which covers one member, many members, and one member per site, and `Interaction`, which reads values by path and runs over the sites, pairs within a neighbourhood, or the edges of a network |

The types of the components include the targets of laws and the pairings of transfers. `get_tags` gives the
capability tags of a component. The engine reads the internal terms of `laws.terms`, and users never write them.
`laws.utils` holds `where`, reductions, draws, delays, and calls, and its finders, such as `reductions_in`,
return plain records from which the engine builds its own. The forms the engine runs a law as, such as the update of
agents, the local update of a lattice, a term of a flow, or a rate on a state of a higher order, live in the engine,
which builds them from the public fields of the laws.

`skcomplex.systems` holds `BaseSystem`, the base of system classes, and `System`, the composite of
elements, interactions, and nested systems.

### The engine

The packages of `skcomplex.engine` run systems. The table lists them in their import order too, and the
[API policy](../api_policy.md) says which of their names are public.

| Package | What it holds |
| --- | --- |
| `types` | The types of the engine |
| `problems` | The compiled problems, their layouts of states and constants, and their numeric functions |
| `backends` | The NumPy, Numba, and JAX [backends](glossary.md#backend), which lower expressions to numeric functions |
| `compile` | The compilers and the passes that turn a system into a problem |
| `solvers` | The solver contract, `step_count`, and every solver |
| `runtime` | Clocks, observers, and trajectories |
| `viz` | The visuals and the Rerun observer |
| `translators` | The translators of system files of other tools |

`types` exports the few types that the systems, the analyses, and the experiments read too, such as `TracedFunction`,
and its private sibling `_enums` holds the enumerations that only the engine reads. `problems` exports the problems,
layouts, kernels, and records that a system package reads, and keeps the rest private. `compile` exports `BaseCompiler`,
`BasePass`, and `BaseLowering`, through which a system package brings a form of its own, the compilers and rules that
the systems of the library use, such as `OperatorCompiler` and `TableRule`, and `HilbertSpaceError`. `translators`
holds translators such as `SystemDynamicsTranslator`.

### Analysis and experiments

Two packages study runs. `skcomplex.analysis` holds the analysis functions of
systems, trajectories, and data, and their frozen results, with the types that only they read in
`skcomplex.analysis.types`. `skcomplex.experiments` holds the experiment functions over designs of
constants, scenarios, and replicates, sensitivity, basin stability, orbit diagrams, calibration, and the
identification of a system from data. Its `types` hold the rows of a design, the systems it runs, the scorers of its
runs, the metrics of its fits, and the runs of data it identifies a system from.

### The gallery

The gallery lives in `docs/examples`. A script `plot_<system>.py` lives in the folder of its field and subfield, such as
`physics/mechanics` or `biology/ecology`, and defines its system as a class, runs it, and checks its results. Code that
the scripts of one field share lives in `docs/examples/shared/<field>`, such as the kinetics of biology. Code that
several fields share lives in `docs/examples/shared/general`, such as its `agents` or `reactions`, described in [General
realizations](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md). Every
system is written with the same public classes as a custom system, so its script also serves as a pattern.
