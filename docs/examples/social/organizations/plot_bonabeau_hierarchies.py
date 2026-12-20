"""
# Bonabeau hierarchies

Agents that wander on a grid fight whenever they meet, and winning makes the next win more likely. At high density the
fights are frequent enough to outrun the slow decay of strength, so a few agents become dominant and many become
subordinate, while sparse agents stay alike.
"""

# %%
# Half of the cells of a 20 x 20 torus hold an agent. The default blueprint colors each agent by its strength, on a
# range that widens as the strengths spread, so the dominant agents stand out in yellow and the subordinate ones in
# purple.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


@runtime_checkable
class ContenderView(AgentViewProtocol, Protocol):
    """View of an agent of the Bonabeau hierarchy system, with its strength as an attribute."""

    strength: float


class ContenderElement(Element):
    """Agent of the Bonabeau system.

    It wanders on a grid and fights the agents it runs into, by the rule of `WanderInteraction`, which holds `eta` and
    `relaxation`. Every step an agent's strength relaxes by the factor `1 - relaxation`, and the agent tries to step
    into a random neighbouring cell. An attacker beats the occupant with probability `1 / (1 + exp(eta * (h_occupant -
    h_attacker)))`, the winner gains 1 and the loser loses 1, and a winning attacker swaps places with the occupant.
    Agents differ only by their strength, so the swap exchanges their strengths.

    Args:
        label:
            The label of the agent or group.

        strength:
            The initial strength `h`.

        x:
            The column of the cell of the contender on a lattice, one per contender or shared.

        y:
            The row of the cell of the contender on a lattice, one per contender or shared.

        n_members:
            The number of members, or `None` for one.

        space:
            The lattice the contenders live on, whose axes `x` and `y` make `x` and `y` their cell, or `None`.
    """

    _visual = ('agents', {'color_by': 'strength'})

    def __init__(
        self,
        label: str,
        *,
        strength: object = 0.0,
        x: object = 0,
        y: object = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.strength = strength
        self.x = x
        self.y = y


class WanderInteraction(Interaction):
    """Wander and fight of the contenders of the Bonabeau system.

    Every step every contender relaxes its strength by the fraction `relaxation`, then steps into a random neighbouring
    cell, and when the cell is occupied it fights the occupant, winning with the probability
    `1 / (1 + exp(eta (s_occupant - s_agent)))`. The winner gains one unit of strength and takes the cell, and the loser
    loses one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of contenders.

        eta:
            The sensitivity of the outcome of a fight to the strength difference.

        relaxation:
            The fraction of its strength an agent loses every step.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        eta: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        relaxation: Annotated[object, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.eta = eta
        self.relaxation = relaxation

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the wander and fight of every contender as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._wander)]

    def _fight(self, agent: ContenderView, occupant: ContenderView, system: SystemView) -> None:
        """Fight the occupant of a cell and take its place on a win."""
        wins = system.random_state.random() < 1 / (
            1 + np.exp(np.clip(system.get_parameter('eta') * (occupant.strength - agent.strength), -50, 50))
        )
        if wins:
            agent.strength, occupant.strength = occupant.strength - 1, agent.strength + 1
        else:
            agent.strength, occupant.strength = agent.strength - 1, occupant.strength + 1

    def _wander(self, agent: ContenderView, system: SystemView) -> None:
        """Relax the strength, then step into a random neighbouring cell.

        An occupied cell makes the agent fight its occupant.

        Args:
            agent:
                The contender.

            system:
                The system.
        """
        agent.strength *= 1 - system.get_parameter('relaxation')
        cells = agent.get_neighbor_cells()
        cell = cells[int(system.random_state.integers(len(cells)))]
        occupants = [
            other
            for other in agent.get_neighbors()
            if isinstance(other, ContenderView)
            and tuple(np.ravel(np.asarray(other.location))) == tuple(np.ravel(np.asarray(cell)))
        ]
        if occupants:
            self._fight(agent, occupants[0], system)
            return
        agent.move_to(cell)


class BonabeauHierarchiesSystem(BaseSystem):
    """The Bonabeau system.

    A hierarchy of strengths emerges above a critical density of agents. The system has the group `contenders`.

    Args:
        shape:
            The number of columns and rows of the grid.

        density:
            The share of cells with an agent.

        eta:
            The sensitivity of the outcome of a fight to the strength difference.

        relaxation:
            The fraction of its strength an agent loses every step.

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
        - Bonabeau, Theraulaz, and Deneubourg 1995
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('hierarchy', 'agents', 'grid', 'phase transition')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        density: float = 0.5,
        eta: float = 1.0,
        relaxation: float = 0.1,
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
        self.shape = shape
        self.density = density
        self.eta = eta
        self.relaxation = relaxation

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        size = int(self.shape[0] * self.shape[1] * self.density)
        cells = check_random_state(self.random_state).permutation(self.shape[0] * self.shape[1])[:size]
        contenders = ContenderElement(
            'contenders',
            x=np.asarray(cells) % self.shape[0],
            y=np.asarray(cells) // self.shape[0],
            n_members=size,
            space=LatticeSpace((self.shape[0], self.shape[1]), boundary='periodic', capacity=1),
        )
        return System(
            self.label,
            elements=[contenders],
            interactions=[WanderInteraction('wander', target='contenders', eta=self.eta, relaxation=self.relaxation)],
        )


SYSTEM = 'bonabeau_hierarchies'

system = BonabeauHierarchiesSystem(density=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=100)

# %%
# Spread of strengths against density
# -----------------------------------
# Every fight moves one unit of strength from the loser to the winner, and every step removes a tenth of each strength.
# The more often agents meet, the further the strengths spread before the decay pulls them back, so the standard
# deviation of the strengths after 100 steps should grow with the density, from about 1 for sparse agents to about
# 10 when most cells are full.

densities = np.linspace(0.1, 0.8, 8)
spread_runs = []
for density in densities:
    runs = [
        BonabeauHierarchiesSystem(density=density, random_state=seed).prepare().simulate(horizon=100)
        for seed in range(3)
    ]
    finals = [run.get_agents('contenders', len(run.times) - 1).values['strength'] for run in runs]
    spread_runs.append([np.std(final) for final in finals])
spreads = np.asarray(spread_runs)
fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(densities, spreads.mean(axis=1), yerr=spreads.std(axis=1), marker='o', capsize=3)
ax.set_xlabel('density of agents')
ax.set_ylabel('standard deviation of strength')
ax.set_title('Denser crowds build steeper hierarchies')
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and strengths spread far more at a high density than at a
# low one.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with a fixed random state and its tuned settings."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(BonabeauHierarchiesSystem(density=0.5, random_state=0))

sparse = _values(_run(BonabeauHierarchiesSystem(density=0.05, random_state=0), 100), 'contenders', 'strength')
dense = _values(_run(BonabeauHierarchiesSystem(density=0.8, random_state=0), 100), 'contenders', 'strength')
assert dense.std() > 3 * sparse.std()
