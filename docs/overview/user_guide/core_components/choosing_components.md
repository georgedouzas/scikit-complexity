# Choosing components

Four questions, asked in order, lead from the features of a problem to the components that model it. They fix the
element, the space, the interactions, and the kinds of their laws, and a [`System`](systems.md#system) then holds the
components. [How the components fit](index.md) explains each family, and each leaf links the reference section of its
component.

```mermaid
flowchart TD
    A[A problem] --> B{Is it one amount, a vector, or many members?}
    B --> C{Where do the members sit?}
    C --> D{Who acts with whom?}
    D --> E{Does the state flow or step?}
    E --> F[System]
```

A problem with one amount skips the second question, since one amount needs no space.

## Is it one amount, a vector, or many members?

This question fixes the element, the component that holds the values. One amount, or a few named numbers, sits in one
element. A vector, such as the position of a body, is one value with several entries. Many alike units, such as the
people of an epidemic or the cells of a grid, are the members of one element, and a quantity that has a value at every
site of a space has one member per site.

```mermaid
flowchart TD
    A{Is it one amount, a vector, or many members?} -->|one amount or a few named numbers| B{Is the model a class of its own?}
    B -->|no, the numbers are data| C["Element(label, states=..., constants=...)"]
    B -->|yes| D[a subclass of Element]
    A -->|a vector, such as a position| E[a value given as a list]
    A -->|many alike members| F["Element(..., constants={'n_members': n})"]
    A -->|a value at every site of a space| G["Element(..., space=...)"]
    A -->|a word or a pattern of tiles| H[WordElement or PatchElement]
```

| Leaf | Component |
| --- | --- |
| the numbers are data | [`Element`](elements.md#element) with `states={'x': 1.0}` |
| the model is a class of its own | a subclass of [`Element`](elements.md#element) whose arguments are its values |
| a vector, such as a position | a value given as a list, such as `states={'x': [0.0, 1.0]}`, or the recipe [`PointElement`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#pointelement) |
| many alike members | [`Element`](elements.md#element) with `n_members` among its constants and one value per member |
| a value at every site of a space | [`Element`](elements.md#element) with `space=`, or `space=network.get_cells('edges')` for the links of a network |
| a word or a pattern of tiles | the recipe [`WordElement`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#wordelement) or [`PatchElement`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#patchelement) |

A value says what it may be through `Annotated`, only where it matters. An amount that cannot be negative, such as a
count or a sum of money, takes its allowed values, `Annotated[float, RealSet.closed_open(0, oo)]`, a category takes its
names, `Annotated[str, {'S', 'I', 'R'}]`, and an angle wraps around with [`Period`](elements.md#period)`(2 * pi)`.
[`Quantity`](elements.md#quantity) names what a value measures, such as an energy, [`Member`](elements.md#member) points
at a member of another element, and [`Tensor`](elements.md#tensor) gives the symmetry of a matrix.

## Where do the members sit?

This question fixes the space of an element, which places its members and says who neighbours whom. Members on a grid of
cells sit on a lattice. Members joined by contacts, roads, or trades sit on the nodes of a network. Members that move
freely, such as particles or animals, sit in continuous space.

```mermaid
flowchart TD
    A{Where do the members sit?} -->|on a grid of cells| B[LatticeSpace]
    A -->|on the nodes of a network| C[NetworkSpace]
    A -->|anywhere, moving freely| D[ContinuousSpace]
    A -->|on an irregular domain| E[CellComplexSpace]
    A -->|over a position and a trait| F[PhaseSpace]
    B --> G["Neighborhood('radius')"]
    C --> H["Neighborhood('adjacency')"]
    D --> I["Neighborhood('radius')"]
```

| Leaf | Space | Who neighbours whom |
| --- | --- | --- |
| on a grid of cells | [`LatticeSpace`](spaces.md#latticespace) | [`Neighborhood('radius')`](spaces.md#neighborhood), the cells within a radius |
| on the nodes of a network | [`NetworkSpace`](spaces.md#networkspace) | [`Neighborhood('adjacency')`](spaces.md#neighborhood), the nodes joined by an edge |
| anywhere, moving freely | [`ContinuousSpace`](spaces.md#continuousspace) | [`Neighborhood('radius')`](spaces.md#neighborhood), the members within a distance |
| on an irregular domain | [`CellComplexSpace`](spaces.md#cellcomplexspace) of a mesh | the nodes that share a cell |
| over a position and a trait | [`PhaseSpace`](spaces.md#phasespace) | the classes at the same position |

An element takes the space as `space=...`. In a continuous space the values named after its axes, such as `x` and `y`,
are the positions of the members.

## Who acts with whom?

This question fixes the interactions and how they bind elements. Every interaction is an
[`Interaction`](interactions.md#interaction) that sets its laws, either a subclass whose `_prepare` sets `laws_` or a
one-off interaction, `Interaction('decay', laws=lambda s: [...])`. The leaves below differ
only in how the interaction binds elements.

```mermaid
flowchart TD
    A{Who acts with whom?} -->|named elements| B["roles, such as target='ball'"]
    A -->|the two ends of every link| C["space=network.get_cells('edges')"]
    A -->|the members of every hyperedge| D["space=network.get_cells('hyperedges')"]
    A -->|members in random groups| E["space=CellSpace(kind='partition', params={'size': k})"]
    A -->|every member with its neighbours| F["space=CellSpace(kind='neighborhoods')"]
    A -->|every pair of close members| G["space=Neighborhood('radius', {'radius': r})"]
```

| Leaf | Space | The laws read |
| --- | --- | --- |
| named elements | none, or the space of the system | the values by path, such as `s.get_value('ball.x')` |
| the two ends of every link | `network.get_cells('edges')`, or the name of a layer | `at='source'` and `at='target'`, such as `s.get_value('people.x', at='source')` |
| the members of every hyperedge | `network.get_cells('hyperedges')`, with `size=k` for those of `k` members | `at='member'`, `at='others'`, and `at='members'` |
| members in random groups | [`CellSpace(kind='partition', params={'size': k})`](interactions.md#random-groups) | `at='member'`, `at='others'`, and `at='members'` |
| every member with its neighbours | `CellSpace(kind='neighborhoods')` | `at='member'`, `at='others'`, and `at='members'` |
| every pair of close members | `Neighborhood('radius', {'radius': r})` | `at='first'` and `at='second'` |

Inside the laws, the `neighbors` reduction reads the neighbours of every member, such as
`neighbors(s.get_value('people.other').x, kind='mean')`.

The shared recipes of the gallery, on the page [General
realizations](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md), cover
interactions that several fields use, such as
[`MovementInteraction`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#movementinteraction)
and
[`ChoiceInteraction`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#choiceinteraction),
and reactions at a product propensity with
[`ReactionInteraction`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#reactioninteraction).
The recipes are not installed with the package, so a model copies the one it needs.

## Does the state flow or step?

This question fixes the kind of each law, and the kinds fix the time of the system, which is never given. A state that
changes at every instant, such as a temperature or the size of a large population, flows. A state that changes once per
round, such as a yearly census or the move of a player, steps. A problem that asks for a balance or an optimum, and not
for a path, has no time at all.

```mermaid
flowchart TD
    A{Does the state flow or step?} -->|it changes at every instant| B{By what?}
    B -->|a rate| C[DynamicLaw with a rate]
    B -->|a rate with a random term| D[DynamicLaw with a noise]
    B -->|random events| E[DynamicLaw with jumps]
    B -->|a threshold that is crossed| F[DynamicLaw with events]
    A -->|it changes once per round| G[DynamicLaw with an update]
    A -->|the answer is a balance or an optimum| H[StaticLaw with a constraint or an objective]
```

| Leaf | Law | Time |
| --- | --- | --- |
| a rate | the `rate` of a [`DynamicLaw`](laws.md#dynamiclaw), such as `DynamicLaw(target=x.diff(t), rate=-k * x)` | continuous |
| a rate with a random term | the `noise` of a [`DynamicLaw`](laws.md#dynamiclaw) beside a rate | continuous |
| random events | the `jumps` of a [`DynamicLaw`](laws.md#dynamiclaw), with a change of each state | continuous |
| a threshold that is crossed | the `events` of a [`DynamicLaw`](laws.md#dynamiclaw) | continuous |
| the next value at a step | the `update` of a [`DynamicLaw`](laws.md#dynamiclaw), also for the update functions of agents and for the local laws of cells with a `neighborhood` | discrete |
| a balance | the `constraint` of a [`StaticLaw`](laws.md#staticlaw) | none |
| an optimum | the `objective` of a [`StaticLaw`](laws.md#staticlaw) | none |

A flow that moves an amount from one stock to another is one `DynamicLaw` whose target maps each stock to the sign of
its change, `DynamicLaw(target={s.get_value('crowd.alive'): -1, s.get_value('crowd.dead'): +1}, rate=f,
label='deaths')`. An `update` beside rates corrects a value after every step, such as a wall that keeps $x$ at $|x|$.
`prepare` records the problem the kinds add up to in `form_`.

## A worked path

The four questions lead one problem to its components. A population of people lives on a friendship network, and each
day every person moves their opinion halfway towards the mean opinion of their friends.

1. There are many alike people, each with an opinion `x`, so the element is an [`Element`](elements.md#element) with one
opinion per person. 2. The people sit on the nodes of a network, so the space is a
[`NetworkSpace`](spaces.md#networkspace). 3. Each person reads the mean of their neighbours, so the interaction binds
the people as its role `target` and its law reads `neighbors(s.get_value(f'{self.target}.other').x, kind='mean')`. 4.
The opinions change once a day, so the law is a [`DynamicLaw`](laws.md#dynamiclaw) with an `update`, and the system
steps.

The network is a path of three people with the opinions 0, 3, and 9.

```python
import networkx as nx

from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System
from skcomplex.types import Role


class AveragingInteraction(Interaction):
    def __init__(self, label, *, target: Role = 'people'):
        super().__init__(label)
        self.target = target

    def _prepare(self, s):
        super()._prepare(s)
        x = s.get_value(f'{self.target}.x')
        self.laws_ = [
            DynamicLaw(target=x, update=(x + neighbors(s.get_value(f'{self.target}.other').x, kind='mean')) / 2)
        ]


friends = NetworkSpace(nx.path_graph(3))
people = Element('people', states={'x': [0.0, 3.0, 9.0]}, space=friends)
society = System(components=[people, AveragingInteraction('averaging')]).prepare()
trajectory = society.simulate(horizon=20)
trajectory.get_values('people.x')[[0, 1, 20]].round(3).tolist()
```

After one day the opinions read 1.5, 3.75, and 6.0, and after twenty days all three agree on 3.75. The middle person has
two friends, so the consensus weighs each opinion by the number of friends, $(0 + 2 \cdot 3 + 9) / 4$. The prepared
system confirms the choices of the four questions.

```python continuation
society.form_, sorted(society.get_tags().system_tags.space)
```

The form is `'discrete map'`, the next values that the update law sets once per step, and the space `['network']`.
