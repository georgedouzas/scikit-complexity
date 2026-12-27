# Constraints and search

A system can search for a solution step by step. It anneals an objective, optimises it with a population of
candidates, or satisfies logical constraints. Each search is an interaction on a group, so a run records its progress
like any other dynamics.

## Annealing

Simulated annealing proposes a random move and accepts it with a probability that falls as the move worsens the
objective and as the search cools. Twenty candidates anneal towards the minimum of $(x - 2)^2$ at a temperature
$T / (1 + t)$ that falls with time. The interaction gives this objective as the `objective` of a `StaticLaw`, and a
`MetropolisSolver` moves the candidates. The solver samples states that live on a space, so the candidates sit on the
sites of a one-dimensional [`LatticeSpace`](../core_components/spaces.md#latticespace). Every sweep is one step.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import StaticLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.solvers import MetropolisSolver
from skcomplex.systems import System


def cooled(s):
    x = s.target.x
    return [StaticLaw(objective=(x - 2) ** 2 / (s.T / (1 + s.t)), over=x)]


candidates = Element('candidates', values={'x': np.zeros(20)}, space=LatticeSpace(20))
anneal = Interaction('anneal', roles={'target': 'candidates'}, constants={'T': 1.0}, laws=cooled)
solver = MetropolisSolver(moves={'candidates.x': 'gaussian'})
system = System(elements=[candidates], interactions=[anneal], solver=solver, random_state=0)
values = system.prepare().simulate(horizon=200).get_values('candidates.x')
round(float(abs(values[0] - 2).mean()), 2), round(float(abs(values[-1] - 2).mean()), 2)
```

The mean distance of the candidates from 2 falls from 2.0 at the start to 0.04 after 200 steps. The objective reads no
neighbours, so every candidate searches alone.

`MetropolisSolver` runs no other laws, so anything that tracks the search, such as the lowest energy so far, goes in a
nested system, as in the annealing of the [evolutionary optimisers][evolutionary-optimisers] of the gallery.

## Populations of candidates

In a particle swarm every candidate moves with a velocity that pulls it towards the best position it has seen and
towards the best position of the swarm. Here 40 candidates search the plane for 20 steps for the minimum of the
Rastrigin function, which is 0 and lies among many local minima. The update function `fly` is the `update` of a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) on the whole system. It reads and writes the vector states of the
candidates, takes its random numbers from `system.random_state` so that runs with the same seed repeat, and replaces
the state `best` of a candidate only by a position with a lower value.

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

The lowest value the swarm has seen falls from 13.2 at the start to 0.7 after 20 steps. The
[evolutionary optimisers][evolutionary-optimisers] of the gallery drive the algorithms of the library pymoo in the same
way, with differential evolution, a particle swarm, an evolution strategy, and covariance matrix adaptation.

## Logical constraints

A search that needs a solver of its own is an interaction that calls that solver in its update function. The
[satisfiability of a perceptron][perceptron-satisfiability] in the gallery passes logical constraints one step at a
time to one PySAT solver, which keeps what it has learned. Each constraint is either a clause, which holds when at
least one of its literals holds, or a cardinality constraint, a bound on how many literals hold. At every step the
interaction reports whether the constraints so far can all hold.

[evolutionary-optimisers]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/evolutionary_computation/plot_evolutionary_optimisers.py
[perceptron-satisfiability]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/computer_science/neural_networks/plot_perceptron_satisfiability.py
