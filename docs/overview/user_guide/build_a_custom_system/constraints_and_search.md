# Constraints and search

This page lets a system search for a solution step by step. It anneals an objective, optimises it with a population of
candidates, or satisfies logical constraints. Each search is an interaction on a group, so a run records its progress
like any other dynamics.

## Annealing

This section anneals twenty candidates towards the minimum of `(x - 2)^2`. Simulated annealing proposes a random move
and accepts it with a probability that falls as the move worsens the objective and as the search cools. An interaction
gives the objective over a temperature that falls with the time, here `T / (1 + t)`, as an `ObjectiveLaw`, and a
[`MetropolisSolver`](../core_components/laws.md#objectivelaw) moves the candidates. The candidates form a group on
the sites of a one-dimensional [`LatticeSpace`](../core_components/spaces.md#latticespace), and every sweep is one
step.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import System


def cooled(s):
    x = s.target.x
    return [StaticLaw(objective=(x - 2) ** 2 / (s.target.T / (1 + s.t)), over=x)]


candidates = Element('candidates', values={'x': np.zeros(20), 'T': 1.0}, space=LatticeSpace(20))
anneal = Interaction('anneal', roles={'target': 'candidates'}, laws=cooled)
solver = MetropolisSolver(
    moves={'candidates.x': 'gaussian'},
    neighborhood=Neighborhood('radius', {'radius': 1, 'metric': 'manhattan'}),
)
system = System(elements=[candidates], interactions=[anneal], solver=solver, random_state=0)
values = system.prepare().simulate(horizon=200).get_values('candidates.x')
round(float(abs(values[0] - 2).mean()), 2), round(float(abs(values[-1] - 2).mean()), 2)
```

The mean distance of the candidates from 2 falls from 2.0 at the start to 0.04 after 200 steps. Each candidate proposes
a Gaussian move, and a Metropolis acceptance keeps it with a probability that falls as the temperature falls. The
objective reads no neighbours, so every candidate searches alone, and the solver moves every state it names.

The solver of sampling takes no other laws. So what tracks a run, such as the lowest energy so far, sits in a nested
system, as in the annealing of the [evolutionary optimisers][evolutionary-optimisers] of the gallery.

## Logical constraints

A search that needs a solver of its own is an interaction of the field that uses it. The [satisfiability of a
perceptron][perceptron-satisfiability] in the gallery reveals logical constraints step by step to one PySAT solver,
which keeps what it learned. Each constraint is a clause, a disjunction of literals, or a cardinality constraint, a
bound on how many literals hold. The interaction reports at every step whether the constraints so far are satisfiable.

## Populations of candidates

This section optimises an objective with a population of candidates, one generation per step. In a particle swarm,
every candidate moves with a velocity that pulls it towards the best position it has seen and towards the best
position of the swarm. Here 40 candidates search the Rastrigin function, whose many local minima surround the global
minimum 0, for 20 steps in the plane. The rule `fly` is an [`UpdateLaw`](../core_components/laws.md#updatelaw) of the
whole system, which reads and writes the vector states of the candidates.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def rastrigin(x):
    return 10 * x.shape[1] + (x**2 - 10 * np.cos(2 * np.pi * x)).sum(axis=1)


def fly(system):
    agents = system.get_agents('candidates')
    x, v, best = (np.array([getattr(agent, name) for agent in agents]) for name in ('x', 'v', 'best'))
    best = np.where((rastrigin(x) < rastrigin(best))[:, np.newaxis], x, best)
    leader = best[rastrigin(best).argmin()]
    own, shared = system.random_state.random((2, *x.shape))
    v = 0.7 * v + 1.5 * own * (best - x) + 1.5 * shared * (leader - x)
    for agent, *row in zip(agents, x + v, v, best, strict=True):
        agent.x, agent.v, agent.best = row


start = np.random.default_rng(1).uniform(-5.12, 5.12, (40, 2))
candidates = Element('candidates', values={'x': start, 'v': np.zeros((40, 2)), 'best': start}, n_members=40)
search = Interaction('search', roles={'target': 'candidates'}, laws=lambda s: [DynamicLaw(target=s, update=fly)])
swarm = System(elements=[candidates], interactions=[search], random_state=1)
found = swarm.prepare().simulate(horizon=np.arange(21.0)).get_values('candidates.best')
round(float(rastrigin(start).min()), 1), round(float(rastrigin(found[-1].reshape(40, 2)).min()), 1)
```

The lowest value the swarm has seen falls from 13.2 at the start to 0.7 after 20 steps. The search follows these
rules.

- The objective takes the array of candidates, one row per candidate.
- The random numbers come from `system.random_state`, so runs with the same seed repeat.
- The state `best` of a candidate never gets worse, since a new position replaces it only when its value is lower.

The [evolutionary optimisers][evolutionary-optimisers] of the gallery drive the algorithms of the library pymoo in the
same way, with differential evolution, a particle swarm, an evolution strategy, and covariance matrix adaptation.

[evolutionary-optimisers]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/evolutionary_computation/plot_evolutionary_optimisers.py
[perceptron-satisfiability]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/neural_networks/plot_perceptron_satisfiability.py
