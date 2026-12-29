# Linear programs

A linear program finds the least value of a linear objective over variables that satisfy linear equalities and
inequalities. Flux balance analysis sets the fluxes of a cell this way. The `objective` of a
[`StaticLaw`](../core_components/laws.md#staticlaw) that is linear in its values `over`, with `constraint` relations on
them, is solved as a linear program, and the values take an optimal solution at every time of a run. HiGHS solves the
program through `highspy`, which the default install holds.

## A first program

Goods travel over two roads, and the total flow should be as large as it can be. The direct road carries at most its
capacity of 3, and the detour at most 4. The element `flows` holds both flows, and the interaction `Routing` gives the
objective and one constraint per bound. The objective is minimised, so a value to make as large as it can be, such as
a flow or a growth, is minimised with its sign changed. Each constraint is a Sage relation, `==`, `<=`, or `>=`, and
names the value it bounds in `over`.

```python
import numpy as np
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.systems import System
from skcomplex.types import Role


class Routing(Interaction):
    def __init__(self, label, *, routes: Role = 'flows', capacity=3.0):
        super().__init__(label)
        self.routes = routes
        self.capacity = capacity

    def _prepare(self, s):
        super()._prepare(s)
        direct, detour = s.get_value(f'{self.routes}.direct'), s.get_value(f'{self.routes}.detour')
        self.laws_ = [
            StaticLaw(objective=-(direct + detour), over=[direct, detour]),
            StaticLaw(constraint=direct <= s.get_value('capacity'), over=direct),
            StaticLaw(constraint=detour <= 4, over=detour),
            StaticLaw(constraint=direct >= 0, over=direct),
            StaticLaw(constraint=detour >= 0, over=detour),
        ]


routes = Element('flows', states={'direct': 0.0, 'detour': 0.0})
system = System(components=[routes, Routing('routing')]).prepare()
trajectory = system.simulate(horizon=0.0)
trajectory.get_values('flows.objective_0')[0], trajectory.get_values('flows.direct')[0]
```

The objective reaches -7.0, so the total flow is 7, three on the direct road at its capacity and four on the detour. A
run records the variables under their own names and the value of the `k`-th objective under `flows.objective_k`, after
the element that holds the variables.

The relations are linear in the variables. The coefficient of a variable reads no state, while the other terms may read
states, constants, and the time. A relation in one variable is a bound of that variable. The objective is linear in the
variables or a sum of their absolute values. A list of objectives solves in order, and each optimum is kept within a
relative `1e-9` while the next one solves, such as the smallest total flux at the greatest growth.

## When a program has no solution

A program whose constraints cannot all hold raises an `InfeasibleError` by default. The error names the program, the
time, and a smallest set of constraints that cannot hold together. The key `infeasible` of `objective_params` chooses
what happens instead. `'zero'` sets the variables to zero, and `'hold'` keeps their last values. Here the direct road
must carry a demand of 5, more than its capacity of 3.

```python continuation
class Demand(Interaction):
    def __init__(self, label, *, routes: Role = 'flows', demand=5.0):
        super().__init__(label)
        self.routes = routes
        self.demand = demand

    def _prepare(self, s):
        super()._prepare(s)
        direct, detour = s.get_value(f'{self.routes}.direct'), s.get_value(f'{self.routes}.detour')
        self.laws_ = [
            StaticLaw(objective=-(direct + detour), over=[direct, detour], objective_params={'infeasible': 'zero'}),
            StaticLaw(constraint=direct <= 3, over=direct),
            StaticLaw(constraint=detour <= 4, over=detour),
            StaticLaw(constraint=direct >= s.get_value('demand'), over=direct),
            StaticLaw(constraint=detour >= 0, over=detour),
        ]


stuck = System(components=[routes, Demand('demand')]).prepare().simulate(horizon=0.0)
stuck.get_values('flows.direct')[0], stuck.get_values('flows.detour')[0]
```

Both flows are 0.0. The condition `active` of a `StaticLaw` switches a program on and off in the same way: where it is
false, the solve is skipped and the variables are zero.

## Duals

The dual of a constraint is how much the first objective changes when the right side of the constraint grows by one,
such as the shadow price of a metabolite in flux balance analysis. A `StaticLaw` with
`objective_params={'duals': True}` records the dual of each constraint of its interaction under `flows.dual_k`, in the
order of the constraints.

```python continuation
class PricedRouting(Routing):
    def _prepare(self, s):
        super()._prepare(s)
        direct, detour = s.get_value(f'{self.routes}.direct'), s.get_value(f'{self.routes}.detour')
        self.laws_[0] = StaticLaw(objective=-(direct + detour), over=[direct, detour], objective_params={'duals': True})


priced = System(components=[routes, PricedRouting('routing')]).prepare().simulate(horizon=0.0)
[float(priced.get_values(f'flows.dual_{k}')[0]) for k in range(4)]
```

The duals are -1.0, -1.0, 0.0, and 0.0. Each unit of capacity on either road lowers the objective by one, a unit more of
total flow, while the lower bounds at zero hold no flow back.

## Merged programs

A constraint on the variables of an objective joins its program, whichever interaction gives it. So an
[`Interaction`](../core_components/interactions.md#interaction) adds a bound to a program by returning a constraint on
the value it bounds, and the tighter of two bounds holds. Here a road closure limits the detour to 1.

```python continuation
class Closure(Interaction):
    def __init__(self, label, *, routes: Role = 'flows', limit=1.0):
        super().__init__(label)
        self.routes = routes
        self.limit = limit

    def _prepare(self, s):
        super()._prepare(s)
        detour = s.get_value(f'{self.routes}.detour')
        self.laws_ = [StaticLaw(constraint=detour <= s.get_value('limit'), over=detour)]


closed = System(components=[routes, Routing('routing'), Closure('closure')]).prepare()
closed.simulate(horizon=0.0).get_values('flows.objective_0')[0]
```

The objective rises to -4.0, a total flow of 4, three on the direct road and one on the detour. The bound 1 of the
closure is tighter than the bound 4 of the routing, so it holds.

## Switches

A switch turns a reaction or a road on or off, such as a gene knock-out in a metabolic network. It is a constant that a
bound reads. In `v <= 1000 * either(g1 > 0.5, g2 > 0.5)`, the constants `g1` and `g2` are the activities of two genes
that can each make the enzyme of the flux `v`, and `either` of `skcomplex.components.laws.utils` holds when one of its
conditions holds. The capacity of the direct road works as such a switch, and setting it to 0 between runs closes the
road.

```python continuation
system.set_params(routing__capacity=0.0).prepare().simulate(horizon=0.0).get_values('flows.objective_0')[0]
```

The objective rises to -4.0, the flow of the detour alone. A knock-out sets the constant to 0 in one of three ways.

- At construction, such as `Routing('routing', capacity=0.0)`.
- Between runs, with `set_params`, as above.
- During a run, by the `update` of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) of an interaction that reads
  a Boolean node.

## The forms of a program

A linear objective does not decide the form of the system that holds it, and the program solves wherever the form
needs it. Here a store fills at the total flow of the roads, once with a rate and once with a step.

```python continuation
from skcomplex.components.laws import DynamicLaw

store = Element('store', states={'stock': 0.0})
fill = Interaction(
    'fill',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('store.stock').diff(s.get_value('time')),
            rate=s.get_value('flows.direct') + s.get_value('flows.detour'),
        )
    ],
)
step = Interaction(
    'step',
    laws=lambda s: [
        DynamicLaw(
            target=s.get_value('store.stock'),
            update=s.get_value('store.stock') + s.get_value('flows.direct') + s.get_value('flows.detour'),
        )
    ],
)
filled = System(components=[routes, store, Routing('routing'), fill]).prepare()
stepped = System(components=[routes, store, Routing('routing'), step]).prepare()
flowing = filled.simulate(horizon=np.arange(3.0)).get_values('store.stock')
flowing.round(3).tolist(), stepped.simulate(horizon=2).get_values('store.stock').tolist()
```

Both stores hold 7 after one unit of time and 14 after two, since the roads carry 7 at every time.

- Beside rate laws, the system runs in continuous time, and the program solves first at every evaluation of the rates.
  This is the direct approach. Its rates are only piecewise smooth, so a solver with fixed steps, such as
  `RungeKuttaSolver`, suits it better than an adaptive one.
- Beside update laws, the system steps in discrete time, and each step solves the program first.
- Alone, the program solves at each frame from the current constants.
- In a nested system that steps beside a sibling with rate laws, the program solves at every synchronisation point of
  `CoSimulationSolver`, whatever the length of the interval, and the sibling reads its variables as held inputs. This is
  the static optimisation approach.
- In a group on the sites of a lattice, the program solves per member where `active` holds, each with its own warm
  start.

## Issues of linear programs

`prepare` checks a program first and raises a `ValidationError` that lists each issue. An inequality without its
`over` is one of them, since a program gathers the bounds of each variable from every interaction.

```python continuation
from skcomplex.errors import ValidationError


class OpenClosure(Closure):
    def _prepare(self, s):
        super()._prepare(s)
        self.laws_ = [StaticLaw(constraint=s.get_value(f'{self.routes}.detour') <= s.get_value('limit'))]


try:
    System(components=[routes, Routing('routing'), OpenClosure('closure')]).prepare()
except ValidationError as error:
    message = str(error)
message
```

The message says that the inequality of `closure` holds in a linear program, so it names the value it bounds, which a
`StaticLaw` gives in `over`, such as `StaticLaw(constraint=flux >= -uptake, over=flux)`. The other issues are these,
with their codes.

| Code | Cause | Fix |
| --- | --- | --- |
| `linear-program-form` | A relation is not linear in the variables, or a coefficient of a variable reads a state | Write the relation in linear form |
| `linear-program-objectives` | Two interactions give objectives to one program | Give one `StaticLaw` with a list of objectives |
| `linear-program-variable` | No constraint bounds a variable, so the optimum is unbounded | Bound it, such as `StaticLaw(constraint=v >= 0, over=v)` |

## Elementary modes

The analysis `elementary_modes` enumerates exactly the generators of the steady-state cone of a program, with the Parma
Polyhedra Library. The steady-state cone holds the flux vectors that leave every internal metabolite unchanged. The
kind `'modes'` gives the elementary modes, and the kind `'pathways'` the extreme pathways. The number of modes grows
combinatorially, so the enumeration stops after `timeout` seconds with `EnumerationLimitError`.

## Metabolism

The metabolic systems of the gallery are built from the components above. A metabolic network is an element with one
flux per reaction, which the program sets, one switch per gene, and a lower and an upper bound per reaction. In the
smallest case, a cell takes up at most 10 units of a nutrient, grows on it, and
may leak it, and the program finds the fluxes of the largest growth.

```python
from skcomplex.systems import Element
from skcomplex.systems import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.systems import System


def balance(s):
    uptake, growth, leak = s.get_value('cell.uptake'), s.get_value('cell.growth'), s.get_value('cell.leak')
    return [
        StaticLaw(objective=-growth, over=[uptake, growth, leak]),
        StaticLaw(constraint=uptake - growth - leak == 0, over=uptake),
        StaticLaw(constraint=uptake <= s.get_value('supply'), over=uptake),
        *(StaticLaw(constraint=flux >= 0, over=flux) for flux in (uptake, growth, leak)),
    ]


cell = Element('cell', states={'uptake': 0.0, 'growth': 0.0, 'leak': 0.0})
metabolism = Interaction('metabolism', constants={'supply': 10.0}, laws=balance)
fluxes = System(components=[cell, metabolism]).prepare().simulate(horizon=0.0)
[float(fluxes.get_values(f'cell.{name}')[-1]) for name in ('uptake', 'growth', 'leak')]
```

The whole uptake of 10 goes into growth, and nothing leaks.

These scripts of the gallery build larger networks.

- One organism: [flux balance analysis][flux-balance], its [dynamic][dynamic-fba] and [regulatory][regulatory-fba]
  forms, [metabolic perturbations][metabolic-perturbations], and the [elementary flux modes][elementary-flux-modes] of
  a small network.
- Communities: [flux balance of a community][community-fba], its [dynamic form for several
  species][dynamic-multispecies-fba], and [colonies on a lattice][comets].

The scripts on the E. coli core model need COBRApy, a library of the gallery, as
[Install](../install.md#libraries-of-the-gallery) says.

## Isotope labelling

The [carbon-13 metabolic flux analysis][carbon13-mfa] of the gallery uses isotope labelling. It takes the atom
transitions of the reactions, the isotopomer fractions of a substrate, and the measured fragments. From these it
simulates the mass isotopomer distributions by elementary metabolite units. It fits the fluxes to the measurements
from seeded starts, with 95% intervals and a chi-square test.

[carbon13-mfa]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_carbon13_mfa.py
[comets]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_comets.py
[community-fba]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_community_fba.py
[dynamic-fba]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_dynamic_fba.py
[dynamic-multispecies-fba]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_dynamic_multispecies_fba.py
[elementary-flux-modes]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_elementary_flux_modes.py
[flux-balance]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_flux_balance.py
[metabolic-perturbations]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_metabolic_perturbations.py
[regulatory-fba]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/systems_biology/plot_regulatory_fba.py
