# Check a system

This tutorial checks a [system](glossary.md#system) before it runs. It prepares the predator and prey model of the
[build tutorial](build_a_custom_system/index.md), reads what each component says about itself and what the prepared
system found, and triggers the validation errors a builder meets most, each with its message and its fix.

## The running example

The model is the cycle of the snowshoe hare and the Canada lynx, with the rates that Carpenter (2018) estimated from
the pelt records of the Hudson's Bay Company. Two elements hold the populations and one interaction holds the equations
of Lotka and Volterra. The runs start from the records of 1900, 30.0 thousand hares and 4.0 thousand lynx.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Predation(Interaction):
    def __init__(self, label, *, prey: Role, predators: Role, r=0.55, a=0.028, b=0.024, d=0.80):
        super().__init__(label)
        self.prey = prey
        self.predators = predators
        self.r = r
        self.a = a
        self.b = b
        self.d = d

    def _prepare(self, s):
        super()._prepare(s)
        x, y = s.prey.x, s.predators.x
        self.laws_ = [
            DynamicLaw(target=x.diff(s.t), rate=s.r * x - s.a * x * y),
            DynamicLaw(target=y.diff(s.t), rate=s.b * x * y - s.d * y),
        ]


system = System(
    elements=[Element('prey', values={'x': 30.0}), Element('predators', values={'x': 4.0})],
    interactions=[Predation('predation', prey='prey', predators='predators')],
)
system.prepare()
[(component.label, type(component).__name__) for component in (*system.elements, *system.interactions)]
```

`prepare` checks the components of the [System](core_components/systems.md#system) and returns the system itself, which
keeps them in its attributes `elements` and `interactions`. Here it holds the populations `prey` and `predators`, and
the interaction `predation`, whose [model parameters](glossary.md#model-parameter) are the four rates.

## Tags

Every component says what it is through its [tags](glossary.md#tag). `get_tags()` returns one `Tags` whose `kind`
says what the object is and whose `system_tags` hold what it holds. `get_tags()` of a [law](glossary.md#law) returns its
kind, its form, and the time it runs in. `get_tags()` of a prepared system joins those of all its laws with the
[domains](glossary.md#domain) of its [states](glossary.md#state), the set of values a state may take, such as `real`,
and adds the form of its problem.

```python continuation
tags = system.get_tags().system_tags
sorted(tags.time), sorted(tags.laws), sorted(tags.domains), tags.randomness
```

The system runs in continuous time, its laws are rates, its states are real numbers, and it draws no random numbers. So
it is an [ordinary differential equation](glossary.md#ordinary-differential-equation). The tags of one law and one
element show where each tag comes from.

```python continuation
law = RateLaw.get_tags().law_tags
prey = system.elements[0]
law.kind, sorted(law.time), sorted(prey.get_tags().system_tags.domains)
```

The rate laws of `predation` give the [law kind](glossary.md#law-kind) `rate` and the time `continuous`, and the element
`prey` gives the domain `real`. The tags of an interaction written by hand leave its laws unknown, so ask the
prepared system for them.
The component pages list the tags of every [element](../../components/elements.md),
[interaction](../../components/interactions.md), [law](../../components/laws.md), [solver](../../components/solvers.md), and
[backend](../../components/backends.md) of the core, each with a compatible and an incompatible example. Start there to find
candidates, and check a candidate in code as the sections below do.

## What a prepared system holds

An element is a plain class whose arguments are its values, and the laws decide what each value is. A value that some
law changes is a [state](glossary.md#state), and any other value is a parameter. `prepare` works this out and keeps
the result in `states_` and `parameters_`.

```python continuation
system.states_, system.parameters_
```

The states are the populations `prey.x` and `predators.x`, and the parameters are the four rates of the interaction,
such as `predation.r`. A value of one member is one number, and an element with `n_members=` holds one value per member.

- An `Element` without `n_members` or `space` is one [member](glossary.md#member) with its values.
- An `Element` with `n_members=` is a [group](glossary.md#group) of many identical members.
- An `Element` with `space=` holds one member per site of the [space](glossary.md#space), and with `on='edges'` or
  `on='hyperedges'` one member per link or hyperedge of a network.

## What an interaction needs

An interaction binds elements to its roles, the named slots it reads and changes, such as `prey` and `predators`.
`get_requirements()` returns what it needs for the arguments it was given, with the roles it binds.

```python continuation
predation = system.interactions[0]
list(predation.get_requirements().roles)
```

`predation` has the roles `prey` and `predators`. The time of a system follows from the kinds of its laws: rates flow in
continuous time, updates step in discrete time, and objectives and constraints alone are static. `form_` names the
problem that `prepare` found.

```python continuation
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

hares = Element('hares', values={'x': 30.0})
flow = Interaction(
    'births', roles={'target': 'hares'}, laws=lambda s: [DynamicLaw(target=s.target.x, rate=0.55 * s.target.x)]
)
step = Interaction(
    'births', roles={'target': 'hares'}, laws=lambda s: [DynamicLaw(target=s.target.x, update=1.55 * s.target.x)]
)
System(elements=[hares], interactions=[flow]).prepare().form_, System(
    elements=[hares], interactions=[step]
).prepare().form_
```

The rate makes an ordinary differential equation, and the update makes a discrete map.

## Validation errors

A component that does not fit raises an error before anything compiles. `prepare` checks the whole system and raises
one error that lists every problem, each with its path, its message, a fix, and its code in brackets. The variants
below rebuild the model with one-off interactions and break one thing at a time.

```python continuation
def births_laws(s):
    return [DynamicLaw(target=s.target.x, rate=0.55 * s.target.x)]


def hunting_laws(s):
    return [DynamicLaw(target=s.prey.x, rate=-0.028 * s.prey.x * s.predator.x)]


births = Interaction('births', roles={'target': 'hares'}, laws=births_laws)
hunting = Interaction('hunting', roles={'prey': 'hares', 'predator': 'lynx'}, laws=hunting_laws)
lynx = Element('lynx', values={'x': 4.0})
pair = System(elements=[hares, lynx], interactions=[births, hunting]).prepare()
round(float(pair.simulate(horizon=1).get_values('hares.x')[-1]), 1)
```

The two populations with births and hunting run without an error. The lynx keep 4.0 thousand without terms of their
own, so the hares grow at the net rate `0.55 - 0.028 * 4.0`, from 30.0 to 46.5 thousand in a year.

### A value the element does not have

The most frequent error binds a role to an element that lacks the value the interaction reads. Here births change the
value `n` of the hares, which have `x`.

```python continuation
from skcomplex.errors import RoleElementError

wrong_state = Interaction(
    'births', roles={'target': 'hares'}, laws=lambda s: [DynamicLaw(target=s.target.n, rate=0.55)]
)
try:
    System(elements=[hares], interactions=[wrong_state]).prepare()
except RoleElementError as error:
    message = str(error)
message
```

The error has the code `role-element`. Its message says that the role `target` of births reads the state `n`, but the
element hares bound to it carries `x`. The fix reads `s.target.x`, or gives the element a value `n`. A function passed
as `laws` is checked in the same way, and an error of another kind inside a law reaches the caller unchanged.

### A role bound to a missing element

A role names an element by its [label](glossary.md#label), so a typing error or a forgotten element leaves it bound to
nothing. Here the lynx are left out of the system.

```python continuation
from skcomplex.errors import RoleError

try:
    System(elements=[hares], interactions=[hunting]).prepare()
except RoleError as error:
    message = str(error)
message.splitlines()[-1]
```

The code is `role`. The message says that hunting binds the role `predator` to `lynx`, which is not an element or
group path relative to the root system. The fix adds the element `lynx` to the system, or binds the role to the label
of an element it holds. A [nested system](glossary.md#nested-system) is reached by a path such as `village/farmers`.

### Two components with one label

Every child of a system needs a label of its own, because roles, states, and parameters are named by it.

```python continuation
from skcomplex.errors import LabelError

twins = Element('hares', values={'x': 4.0})
try:
    System(elements=[hares, twins], interactions=[births]).prepare()
except LabelError as error:
    message = str(error)
message.splitlines()[-1]
```

The code is `label`, and the message says that the label `hares` is used by more than one child of the system.
Renaming the second element to `lynx` fixes it.

### A name that does not exist

Model parameters, states, and run parameters are named, and a wrong name fails at once. The system names the birth rate
of the prey `predation__r`, not `predation__alpha`, and its states `prey.x` and `predators.x`.

```python continuation
from skcomplex.errors import ValidationError

messages = []
try:
    system.set_params(predation__alpha=0.6)
except ValueError as error:
    messages.append(str(error).split('. ')[-1])
try:
    system.prepare({'hares.x': 10.0}).simulate(horizon=20)
except ValidationError as error:
    messages.append(str(error))
try:
    system.prepare().simulate(horizon=20, data={'predation.alpha': ([5.0], [0.0])})
except ValidationError as error:
    messages.append(str(error))
messages
```

- `set_params` raises a `ValueError`, as scikit-learn does, and lists the valid parameters of the interaction: `a`, `b`,
  `d`, `label`, `predators`, `prey`, and `r`.
- Data name the variables of the system by their path, start values such as `prey.x` and drive data such as
  `predation.a`. A wrong name, in the data of `prepare` or of `simulate`, raises a `ValidationError` that lists the
  variables of the system and shows how `bindings` maps a name of the data to one of them.

## The solver

The [solver](glossary.md#solver) advances the compiled system. It can be left out, because the tags of a system decide its default solver.
Every solver lists what it runs in the `solver_tags` of its `get_tags()`, and `prepare` rejects a solver whose tags do
not fit the tags of the system with a [TagError][skcomplex.errors.TagError] that names both and what fits, through
`check_compatible`, before it lowers anything.

```python continuation
import numpy as np

from skcomplex.engine.solvers import IterationSolver, RungeKuttaSolver
from skcomplex.errors import TagError

fits = tags.law_forms <= RungeKuttaSolver().get_tags().solver_tags.law_forms
try:
    system.set_params(solver=IterationSolver()).prepare().simulate(horizon=20)
except TagError as error:
    message = str(error)
rk4 = system.set_params(solver=RungeKuttaSolver()).prepare().simulate(horizon=np.arange(21.0))
fits, message, rk4.get_values('prey.x').round(1)[:6].tolist()
```

`RungeKuttaSolver`, the classical Runge-Kutta method of order four, integrates the rates of the model, and its run matches the
default solver of the build tutorial: 30.0, 46.4, 68.5, 81.2, 48.8, 18.6 thousand hares from 1900 to 1905.
`IterationSolver`, which iterates maps, does not run the time `continuous`, and the message says so. The
[solvers page](../../components/solvers.md) lists what every solver supports, and the
[backends page](../../components/backends.md) what every [backend](glossary.md#backend) supports. The tutorial [Simulate](simulate.md) runs the
checked system.
