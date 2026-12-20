"""
# Three-state opinion with undecided agents

Agents on a network are against, undecided, or for, and redraw their opinion from the sum of the opinions of their
neighbours with logistic probabilities. Half of the draws are undecided, and the agents for and against order into a
majority only when the sensitivity to the neighbours is large enough.
"""

# %%
# Two hundred agents with four neighbours each redraw their opinions with the sensitivity `beta = 2`. The default
# blueprint shows the opinions on the network.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import NetworkSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


@runtime_checkable
class UndecidedView(AgentViewProtocol, Protocol):
    """View of a voter of the three-state opinion system.

    Its states and parameters are attributes.
    """

    opinion: float


class UndecidedElement(Element):
    """Voter who is against, undecided, or for, at -1, 0, or 1.

    It redraws its opinion from its neighbours, with the sensitivity that the redraw of `ThreeStateOpinionSystem`
    holds.

    Args:
        label:
            The label of the voter or the group.

        opinion:
            The opinion, -1, 0, or 1.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (-1.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, FiniteEnumeratedSet([-1, 0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.opinion = opinion


class ThreeStateOpinionSystem(BaseSystem):
    """The three-state opinion system on a random regular network.

    The agents are against, undecided, or for. Every step the agents redraw their opinions one after the other in random
    order, each from the sum `x` of the opinions of its neighbours: against with the probability `f(-beta x)`, for with
    `f(beta x)`, and undecided otherwise, where `f(t) = 1 / (2 (1 + exp(-t)))` (Jensen 2023 section 11.5, Project 1).
    Since `f(t) + f(-t) = 1 / 2`, half of the draws are undecided. In mean field, with every agent seeing `q <x>`, the
    mean opinion solves `<x> = tanh(beta q <x> / 2) / 2`, which has a non-zero solution only above `beta_c = 4 / q`. On
    the sparse network, domains of both signs and the undecided half keep the order weaker than in mean field.

    The system has the group `voters`.

    Args:
        n_agents:
            The number of agents.

        degree:
            The number `q` of neighbours of every agent.

        sensitivity:
            The sensitivity `beta` of the opinion to the sum of the opinions of the neighbours.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Jensen 2023
    """

    _topics = ('opinion', 'agents', 'network', 'undecided')

    @staticmethod
    def _get_logistic_half(argument: float) -> float:
        """Return `f(t) = 1 / (2 (1 + exp(-t)))`, the probability of one side.

        Its values lie in (0, 1/2).
        """
        return float(0.5 / (1.0 + np.exp(-np.clip(argument, -500.0, 500.0))))

    def __init__(
        self,
        *,
        n_agents: int = 200,
        degree: int = 4,
        sensitivity: float = 2.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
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
        self.n_agents = n_agents
        self.degree = degree
        self.sensitivity = sensitivity

    @staticmethod
    def _redraw(voter: UndecidedView, system: SystemViewProtocol) -> float:
        """Return the opinion a voter draws from the sum of the opinions of its neighbours."""
        total = sum(neighbor.opinion for neighbor in voter.get_neighbors() if isinstance(neighbor, UndecidedView))
        sensitivity = system.get_parameter('sensitivity')
        against = ThreeStateOpinionSystem._get_logistic_half(-sensitivity * total)
        support = ThreeStateOpinionSystem._get_logistic_half(sensitivity * total)
        draw = float(system.random_state.random())
        if draw < against:
            return -1.0
        return 1.0 if draw < against + support else 0.0

    @staticmethod
    def _vote(system: SystemViewProtocol) -> None:
        """Let every voter redraw its opinion, one after the other in a new random order."""
        voters = list(system.get_agents('target'))
        for index in system.random_state.permutation(len(voters)):
            voter = voters[int(index)]
            if voter.alive and isinstance(voter, UndecidedView):
                voter.opinion = ThreeStateOpinionSystem._redraw(voter, system)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        graph = nx.random_regular_graph(self.degree, self.n_agents, seed=int(rng.integers(2**31)))
        voters = UndecidedElement(
            'voters',
            opinion=rng.choice([-1.0, 0.0, 1.0], self.n_agents),
            n_members=self.n_agents,
        )
        redraw = Interaction(
            'redraw',
            roles={'target': 'voters'},
            params={'sensitivity': self.sensitivity},
            laws=lambda s: [UpdateLaw(s, self._vote)],
        )
        return System(self.label, elements=[voters], interactions=[redraw], space=NetworkSpace(graph))


SYSTEM = 'three_state_opinion'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = ThreeStateOpinionSystem(random_state=0).prepare().simulate(horizon=50, observers=[observer])

# %%
# Order with the sensitivity
# --------------------------
# In mean field the mean opinion solves `<x> = tanh(beta q <x> / 2) / 2`, which leaves zero above `beta_c = 4 / q = 1`.
# On the network the mean opinion should stay near zero at small sensitivity and grow with it, below the mean-field
# curve, while the share of undecided agents stays at one half.

sensitivities = [0.5, 1.0, 2.0, 4.0, 8.0]
order, undecided = [], []
for sensitivity in sensitivities:
    trajectory = ThreeStateOpinionSystem(sensitivity=sensitivity, random_state=0).prepare().simulate(horizon=100)
    opinions = np.array([trajectory.get_agents('voters', frame).values['opinion'] for frame in range(50, 101)])
    order.append(np.mean(np.abs(opinions.mean(axis=1))))
    undecided.append(np.mean(opinions == 0))
grid = np.linspace(0.3, 8, 100)
mean_field = []
for beta in grid:
    x = 0.5
    for _ in range(500):
        x = np.tanh(beta * 4 * x / 2) / 2
    mean_field.append(abs(x))
fig, (ordering, shares) = plt.subplots(1, 2, figsize=(10, 4))
ordering.plot(sensitivities, order, 'o-', label='network')
ordering.plot(grid, mean_field, color='black', linestyle=':', label='mean field')
ordering.set_xlabel('sensitivity beta')
ordering.set_ylabel('|mean opinion|')
ordering.set_title('Order sets in with the sensitivity')
ordering.legend()
shares.plot(sensitivities, undecided, 'o-')
shares.axhline(0.5, color='black', linestyle=':')
shares.set_ylim(0, 1)
shares.set_xlabel('sensitivity beta')
shares.set_ylabel('share undecided')
shares.set_title('Half the draws are undecided')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the mean opinion departs from zero only above the critical
# sensitivity, and half of the draws are undecided.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with the seed 0, unless it holds a seed of its own."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


def _final(trajectory):
    """Return the final numbers against, for, and undecided."""
    return [trajectory.get_values(f'population.{name}')[-1] for name in ('against', 'support', 'undecided')]


check_system(ThreeStateOpinionSystem(random_state=0))

# The mean opinion stays near zero below `beta_c = 4 / q` and departs from it well above.
means = {}
for sensitivity in (0.5, 8.0):
    trajectory = _run(ThreeStateOpinionSystem(sensitivity=sensitivity, random_state=0), 100)
    means[sensitivity] = np.mean(
        [abs(np.mean(_values(trajectory, 'voters', 'opinion', frame))) for frame in range(50, 101)],
    )
assert means[0.5] < 0.1
assert means[8.0] > 3 * means[0.5]

# Half of the draws are undecided, since `f(t) + f(-t) = 1 / 2`.
trajectory = _run(ThreeStateOpinionSystem(n_agents=400, sensitivity=1.0, random_state=0), 20)
undecided = np.mean([np.mean(_values(trajectory, 'voters', 'opinion', frame) == 0) for frame in range(5, 21)])
assert abs(undecided - 0.5) <= 0.03

# The sensitivity is a parameter of the redraw, which the voters read during the run.
built = ThreeStateOpinionSystem(n_agents=20, sensitivity=3.0, random_state=0).prepare().system_
assert built.get_params()['redraw__sensitivity'] == 3.0
calm = built.set_params(redraw__sensitivity=0.0).prepare().simulate(horizon=20)
opinions = calm.get_values('voters.opinion')[1:]
assert abs(float(np.mean(opinions))) < 0.2
