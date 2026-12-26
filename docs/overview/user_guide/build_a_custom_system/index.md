# Build a custom system

This tutorial builds one model three ways: from the components of the core, from a table of reactions, and as a
system class with model constants. The model is the predator and prey cycle of the snowshoe hare and the Canada lynx,
and every later tutorial of the guide starts from it.

## The data

The Hudson's Bay Company bought the pelts of hares and lynx from trappers for two centuries, and the counts rise and
fall in cycles of about ten years. Hewitt (1921, *The Conservation of the Wild Life of Canada*) analysed these records.
The counts below are the pelts of 1900 to 1920, in thousands, as distributed with the case study of Carpenter (2018,
*Predator-Prey Population Dynamics: the Lotka-Volterra model in Stan*) in the file
`knitr/lotka-volterra/hudson-bay-lynx-hare.csv` of the Stan example models. That file cites the lecture notes of
Howard (2009) at Texas A&M University, which trace the numbers through the notes of Mahaffy (Math 636,
San Diego State University) to Purves, Sadava, Orians, and Heller, *Life: The Science of Biology*.

```python
import numpy as np

years = np.arange(1900, 1921)
hares = np.array(
    [30.0, 47.2, 70.2, 77.4, 36.3, 20.6, 18.1, 21.4, 22.0, 25.4, 27.1]
    + [40.3, 57.0, 76.6, 52.3, 19.5, 11.2, 7.6, 14.6, 16.2, 24.7]
)
lynx = np.array(
    [4.0, 6.1, 9.8, 35.2, 59.4, 41.7, 19.0, 13.0, 8.3, 9.1, 7.4]
    + [8.0, 12.3, 19.5, 45.7, 51.1, 29.7, 15.8, 9.7, 10.1, 8.6]
)
int(years[hares.argmax()]), int(years[lynx.argmax()])
```

The hares peak in 1903 and the lynx a year later, in 1904. The predators follow their prey.

## The model

Lotka and Volterra wrote the cycle as two equations. Hares `H` are born at the rate `alpha H` and are hunted at the
rate `beta H L`. Lynx `L` gain at the rate `delta H L` from the hares they eat and die at the rate `gamma L`:

```text
dH/dt = alpha H - beta H L
dL/dt = delta H L - gamma L
```

Carpenter estimated `alpha = 0.55`, `beta = 0.028`, `gamma = 0.80`, and `delta = 0.024` per year, the means of the
posterior of a Bayesian fit. The sections below use these rates and start from the records of 1900, 30.0 thousand
hares and 4.0 thousand lynx.

## From the components of the core

Each population is an `Element` with one value `x`, such as `Element('hares', values={'x': 30.0})`. Each term of the
equations is a one-off `Interaction` whose roles name the elements it reads and changes, whose `constants` hold its rate,
and whose `laws` give the rate of change as a function of the namespace `s`, which reads the rate as `s.alpha`. A
value that a law changes is a state, so `x` is a state of both populations.
[How the components fit](../core_components/index.md) explains each component in turn.

```python continuation
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def grow(s):
    return [DynamicLaw(target=s.target.x, rate=s.alpha * s.target.x)]


def hunt(s):
    return [DynamicLaw(target=s.prey.x, rate=-s.beta * s.prey.x * s.predator.x)]


def feed(s):
    return [DynamicLaw(target=s.predator.x, rate=s.delta * s.prey.x * s.predator.x)]


def die(s):
    return [DynamicLaw(target=s.target.x, rate=-s.gamma * s.target.x)]


hare_population = Element('hares', values={'x': 30.0})
lynx_population = Element('lynx', values={'x': 4.0})
births = Interaction('births', roles={'target': 'hares'}, constants={'alpha': 0.55}, laws=grow)
hunting = Interaction('hunting', roles={'prey': 'hares', 'predator': 'lynx'}, constants={'beta': 0.028}, laws=hunt)
feeding = Interaction('feeding', roles={'prey': 'hares', 'predator': 'lynx'}, constants={'delta': 0.024}, laws=feed)
deaths = Interaction('deaths', roles={'target': 'lynx'}, constants={'gamma': 0.80}, laws=die)
pelts = System(
    elements=[hare_population, lynx_population], interactions=[births, hunting, feeding, deaths])
trajectory = pelts.prepare().simulate(horizon=np.arange(21.0))
trajectory.get_values('hares.x').round(1)[:6].tolist()
```

The simulated hares rise from 30.0 to 81.2 thousand in 1903, the year of the highest count of pelts, and fall to 18.6
thousand in 1905. The root mean square difference to the records, 7.8 thousand pelts, measures the fit.

```python continuation
fit = np.sqrt(np.mean((trajectory.get_values('hares.x') - hares) ** 2))
round(float(fit), 1)
```

The system lists the rate of every interaction under its label, as `births__alpha`, so `set_params`, grid searches,
and sweeps reach it.

```python continuation
pelts.get_params()['births__alpha'], pelts.get_params()['deaths__gamma']
```

## From a table of reactions

The model is a set of reactions between two species. A function builds one element per species and one interaction per
row of a table, with a propensity of mass action, the rate constant times the product of the reactant amounts. Each
row holds the reactants, the products, and the rate constant `k`. The same function serves every model of this form.

```python continuation
from skcomplex.components.laws import DynamicLaw


def get_reaction_laws(reactants, products, mode):
    def laws(s):
        amounts = {name: getattr(s, name).x for name in {**reactants, **products}}
        propensity = s.k
        for name, count in reactants.items():
            propensity = propensity * amounts[name] ** count
        changes = {amounts[name]: products.get(name, 0) - reactants.get(name, 0) for name in amounts}
        changes = {amount: change for amount, change in changes.items() if change}
        if mode == 'jump':
            return [DynamicLaw(jumps={'jump': {'frequency': propensity, 'change': changes}})]
        return [DynamicLaw(target=amount, rate=change * propensity) for amount, change in changes.items()]

    return laws


def build_reactions(species, reactions, mode='rate'):
    interactions = []
    for label, (reactants, products, k) in reactions.items():
        roles = {name: name for name in {**reactants, **products}}
        laws = get_reaction_laws(reactants, products, mode)
        interactions.append(Interaction(label, roles=roles, constants={'k': k}, laws=laws))
    elements = [Element(name, values={'x': amount}) for name, amount in species.items()]
    return System(elements=elements, interactions=interactions)


reactions = {
    'births': ({'hares': 1}, {'hares': 2}, 0.55),
    'hunting': ({'hares': 1, 'lynx': 1}, {'lynx': 1}, 0.028),
    'feeding': ({'hares': 1, 'lynx': 1}, {'hares': 1, 'lynx': 2}, 0.024),
    'deaths': ({'lynx': 1}, {}, 0.80),
}
rates = build_reactions({'hares': 30.0, 'lynx': 4.0}, reactions)
rates.prepare().simulate(horizon=np.arange(21.0)).get_values('hares.x').round(1)[:6].tolist()
```

The values match the system above. The same table also runs as random events of single animals, which suits a small
population. Each row is then a jump of a [`DynamicLaw`](../core_components/laws.md#dynamiclaw) in place of the rates.

```python continuation
jumps = build_reactions({'hares': 30, 'lynx': 4}, reactions, mode='jump').prepare()
sorted(jumps.get_tags().system_tags.laws), jumps.get_tags().system_tags.randomness
```

The laws are `['jump']` and the randomness is `'stochastic'`. The scripts of the gallery share a class for such
tables, the [reaction network][reactionnetworksystem] of its general realizations.

## As a system class with model constants

A `BaseSystem` subclass returns its components from `_build_system`, built from its model constants, and `prepare`
keeps them as `system_`, so `set_params`, `clone`, and the experiments of the library change them by name. The class
keeps no horizon, so the caller passes the frame times to `simulate`, here one frame a year for twenty years.

```python continuation
from skcomplex.systems import BaseSystem


class PeltSystem(BaseSystem):
    def __init__(
        self,
        *,
        hares=30.0,
        lynx=4.0,
        alpha=0.55,
        beta=0.028,
        gamma=0.80,
        delta=0.024,
        label='system',
        random_state=None,
        observables=(),
        invariants=None,
        bindings=None,
        learning=None,
        learning_params=None,
        solver='auto',
        solver_params=None,
        backend='auto',
        backend_params=None,
    ):
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.hares = hares
        self.lynx = lynx
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

    def _build_system(self):
        predators = {'prey': 'hares', 'predator': 'lynx'}
        interactions = [
            Interaction('births', roles={'target': 'hares'}, constants={'alpha': self.alpha}, laws=grow),
            Interaction('hunting', roles=predators, constants={'beta': self.beta}, laws=hunt),
            Interaction('feeding', roles=predators, constants={'delta': self.delta}, laws=feed),
            Interaction('deaths', roles={'target': 'lynx'}, constants={'gamma': self.gamma}, laws=die),
        ]
        elements = [Element('hares', values={'x': self.hares}), Element('lynx', values={'x': self.lynx})]
        return System(self.label, elements=elements, interactions=interactions)


system = PeltSystem()
system.prepare().simulate(horizon=np.arange(21.0)).get_values('lynx.x').round(1)[:6].tolist()
```

A faster birth rate of the hares raises their highest count over the twenty years from 81.2 to 85.8 thousand.

```python continuation
faster = system.set_params(alpha=0.65).prepare().simulate(horizon=np.arange(21.0)).get_values('hares.x')
round(float(faster.max()), 1)
```

## The model in the gallery

The [gallery][gallery] of the documentation holds many worked models, one script each. The script of the
[Lotka-Volterra system][lotka-volterra] builds the same model as a system class, with rates of other names and other
default values, draws its cycles, and checks its conserved quantity. A script is not part of the installed package, so
copy what you need from it. The later tutorials write the model with one interaction that holds all four rates.

```python continuation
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
            DynamicLaw(target=x, rate=s.r * x - s.a * x * y),
            DynamicLaw(target=y, rate=s.b * x * y - s.d * y),
        ]


cycle = System(
    elements=[Element('prey', values={'x': 30.0}), Element('predators', values={'x': 4.0})],
    interactions=[Predation('predation', prey='prey', predators='predators')],
)
cycle.prepare().simulate(horizon=np.arange(21.0)).get_values('prey.x').round(1)[:6].tolist()
```

The prey follow the hares above, 30.0, 46.4, 68.5, 81.2, 48.8, and 18.6 thousand in the first years.

## Recipes by kind of system

The pages below build other kinds of system from the same components.

- [Defining elements](defining_elements.md)
- [Kinds of dynamics](kinds_of_dynamics.md)
- [General interactions](general_interactions.md)
- [Delays, events, drivers, and noise](delays_events_drivers_and_noise.md)
- [Stochastic maps](stochastic_maps.md)
- [Anomalous processes](anomalous_processes.md)
- [Geometry of chains](geometry_of_chains.md)
- [Groups of many elements](groups_of_many_elements.md)
- [Lattice systems](lattice_systems.md)
- [Networks](networks.md)
- [Fields](fields.md)
- [Phase-space fields](phase_space_fields.md)
- [Kinetic systems of active particles](kinetic_systems_of_active_particles.md)
- [Agent-based systems](agent_based_systems.md)
- [Cell complexes and link fields](cell_complexes_and_link_fields.md)
- [Rewriting systems](rewriting_systems.md)
- [Quantum systems](quantum_systems.md)
- [Stocks and flows](stocks_and_flows.md)
- [Linear programs](linear_programs.md)
- [Static systems](static_systems.md)
- [Constraints and search](constraints_and_search.md)
- [Control](control.md)
- [Learning by gradient steps](learning_by_gradient_steps.md)

[gallery]: https://georgedouzas.github.io/scikit-complexity
[lotka-volterra]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/biology/ecology/plot_lotka_volterra.py
[reactionnetworksystem]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#reactionnetworksystem
