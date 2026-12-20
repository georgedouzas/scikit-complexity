"""
# Container model of human mobility

Alessandretti, Aslak, and Lehmann describe space as a hierarchy of containers, such as buildings in neighbourhoods in
cities. An individual chooses first at which level to travel and then a destination by the attractiveness of the
containers, so its displacements mix the typical sizes of the containers, the scales of human mobility.
"""

# %%
# Ten individuals move in a nested grid of three levels, every container holding four by four containers of the level
# below, and travel at the three levels with the probabilities 0.6, 0.3, and 0.1. The default blueprint shows their
# positions and the level of their last displacement.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.social.organizations import ExplorerElement, ExplorerView
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role


class ContainerMobilityInteraction(Interaction):
    """Container model of Alessandretti and coauthors.

    It displaces individuals between locations nested in containers. Space is a nested grid of `levels` levels, every
    container of a level split into `side` by `side` containers of the level below, and the containers of the lowest
    level are the locations. The children of every container have attractivenesses drawn from a power law of the
    exponent `exponent` and normalized, and home is the location of the largest attractiveness at every level. Every
    step every individual draws the level-distance `d` of its displacement from `travel`, chooses a container of level
    `d` other than its own among the children of its container of level `d + 1`, by attractiveness, and then descends to
    a location by the attractivenesses of the children at every level below. Every individual has its own hierarchy,
    drawn at its first step, and starts at home.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of individuals.

        levels:
            The number `L` of levels.

        side:
            The number of children of a container along every axis.

        travel:
            The probabilities of displacements at the level-distances 1 to `L`, the same from any distance from home.

        exponent:
            The exponent of the power law of the attractivenesses.

    Raises:
        ValidationError:
            The probabilities of travel do not match the levels, raised by `prepare`.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        levels: Annotated[int, NN] = 3,
        side: Annotated[int, NN] = 4,
        travel: Sequence[float] = (0.6, 0.3, 0.1),
        exponent: Annotated[float, RealSet.open(0, oo)] = 1.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.levels = levels
        self.side = side
        self.travel = travel
        self.exponent = exponent

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The probabilities of travel do not match the levels.
        """
        super()._check()
        if len(self.travel) != self.levels or not np.isclose(sum(self.travel), 1.0):
            error_msg = f'Give {self.levels} probabilities of travel that sum to 1, not {tuple(self.travel)}.'
            raise ValidationError(error_msg)

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the displacement rule.

        Args:
            s:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._move)]

    def _get_attractiveness(self, rng: np.random.Generator) -> list[Array]:
        """Return the attractiveness of every container of every level.

        Child 0 of every container is the largest.
        """
        children = int(self.side) ** 2
        result = []
        for level in range(int(self.levels)):
            parents = children ** (int(self.levels) - level - 1)
            values = np.sort((1 - rng.random((parents, children))) ** (-1 / self.exponent), axis=1)[:, ::-1]
            result.append((values / values.sum(axis=1, keepdims=True)).ravel())
        return result

    def _get_position(self, location: int) -> tuple[float, float]:
        """Return the centre of a location on the nested grid.

        The location is a unit cell of the lowest level.
        """
        side, children = int(self.side), int(self.side) ** 2
        x = y = 0.0
        for level in range(int(self.levels)):
            child = (location // children**level) % children
            x += (child % side) * side**level
            y += (child // side) * side**level
        return x + 0.5, y + 0.5

    def _descend(self, container: int, level: int, attractiveness: list[Array], rng: np.random.Generator) -> int:
        """Return a location inside a container of a level.

        A child is chosen by attractiveness at every level below.
        """
        children = int(self.side) ** 2
        for below in range(level - 1, 0, -1):
            weights = attractiveness[below - 1][container * children : (container + 1) * children]
            container = container * children + int(rng.choice(children, p=weights))
        return container

    def _move(self, system: SystemView) -> None:
        """Displace every individual once.

        The displacement is at a drawn level-distance, to a location chosen by attractiveness.

        Args:
            system:
                The system.
        """
        rng = system.random_state
        memory = system.storage
        children, levels = int(self.side) ** 2, int(self.levels)
        travel = np.asarray(self.travel, dtype=float)
        for individual in cast(list[ExplorerView], system.get_agents(self.target)):
            if f'location {individual.id}' not in memory:
                memory[f'attractiveness {individual.id}'] = self._get_attractiveness(rng)
                memory[f'location {individual.id}'], memory[f'visited {individual.id}'] = 0, {0}
                individual.x, individual.y = self._get_position(0)
            attractiveness = memory[f'attractiveness {individual.id}']
            location = memory[f'location {individual.id}']
            visited = memory[f'visited {individual.id}']
            if not isinstance(attractiveness, list) or not isinstance(location, int) or not isinstance(visited, set):
                continue
            level = int(rng.choice(levels, p=travel)) + 1
            # The location is its digits of base `children`, the lowest level first, and the container of a level its
            # leading digits, so a container of level `level` is the location divided by `children^(level - 1)`.
            own = location // children ** (level - 1)
            siblings = (own // children) * children + np.arange(children)
            weights = attractiveness[level - 1][siblings].copy()
            weights[own % children] = 0.0
            chosen = int(siblings[rng.choice(children, p=weights / weights.sum())])
            location = self._descend(chosen, level, attractiveness, rng)
            visited.add(location)
            memory[f'location {individual.id}'] = location
            individual.x, individual.y = self._get_position(location)
            individual.level = float(level)
            individual.distinct = float(len(visited))


class ContainerMobilitySystem(BaseSystem):
    """The container model of human mobility of Alessandretti, Aslak, and Lehmann.

    Its trajectories cross scales. Space is a hierarchy of `L` levels of containers, a nested grid where every container
    holds `side` by `side` containers of the level below, down to the locations, and every container has an
    attractiveness among its siblings, drawn from a power law. An individual travels at the level-distance `d`, the
    highest level at which its origin and destination differ, with the probability `p_d`, chooses the destination
    container of level `d` among the other children of its container of level `d + 1` by attractiveness, and descends by
    attractiveness to a location (arXiv 2109.07381 Methods, Generating traces). The nested grid, the power law of the
    attractivenesses, and the probabilities of travel that do not depend on the distance from home follow Supplementary
    Note 3. Displacements are a mixture of the scales of the containers, from one cell to `side^(L - 1)` cells.

    The system has the group `individuals`.

    Args:
        n_individuals:
            The number of individuals.

        levels:
            The number `L` of levels.

        side:
            The number of children of a container along every axis.

        travel:
            The probabilities `p_d` of displacements at the level-distances 1 to `L`.

        exponent:
            The exponent of the power law of the attractivenesses.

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
        - Alessandretti, Aslak, and Lehmann 2020
    """

    _topics = ('agents', 'human mobility', 'hierarchy', 'containers', 'scales')

    def __init__(
        self,
        *,
        n_individuals: int = 10,
        levels: int = 3,
        side: int = 4,
        travel: Sequence[float] = (0.6, 0.3, 0.1),
        exponent: float = 1.5,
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
        self.n_individuals = n_individuals
        self.levels = levels
        self.side = side
        self.travel = travel
        self.exponent = exponent

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        individuals = ExplorerElement('individuals', n_members=self.n_individuals)
        displacement = ContainerMobilityInteraction(
            'displacement',
            target='individuals',
            levels=self.levels,
            side=self.side,
            travel=self.travel,
            exponent=self.exponent,
        )
        return System(self.label, elements=[individuals], interactions=[displacement])


SYSTEM = 'container_mobility'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = ContainerMobilitySystem(random_state=0).prepare().simulate(horizon=500, observers=[observer])

# %%
# Displacements at three scales
# -----------------------------
# The lengths of the displacements should split into three bumps, one per level, near one, four, and sixteen cells,
# and the shares of the levels should match the probabilities of travel.

frames = range(1, len(trajectory.times))
x = np.array([trajectory.get_agents('individuals', frame).values['x'] for frame in frames])
y = np.array([trajectory.get_agents('individuals', frame).values['y'] for frame in frames])
levels = np.array([trajectory.get_agents('individuals', frame).values['level'] for frame in frames])[1:]
lengths = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0))
fig, (scales, shares) = plt.subplots(1, 2, figsize=(10, 4))
bins = np.logspace(-0.1, 2, 40)
for level in (1, 2, 3):
    scales.hist(lengths[levels == level], bins=bins, alpha=0.6, label=f'level {level}')
scales.set_xscale('log')
scales.set_xlabel('displacement length')
scales.set_ylabel('displacements')
scales.set_title('A mixture of scales')
scales.legend()
shares.bar([1, 2, 3], [np.mean(levels == level) for level in (1, 2, 3)], label='simulation')
shares.plot([1, 2, 3], [0.6, 0.3, 0.1], 'o', color='black', label='probabilities of travel')
shares.set_xlabel('level-distance')
shares.set_ylabel('share of displacements')
shares.set_title('Levels of travel')
shares.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, individuals travel at every level with its probability
# and farther at higher levels, and probabilities of travel that do not match the levels are rejected.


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


check_system(ContainerMobilitySystem(random_state=0))

travels = _run(ContainerMobilitySystem(n_individuals=20), 300)
levels = np.array([_values(travels, 'individuals', 'level', frame) for frame in range(1, 301)])
np.testing.assert_allclose([np.mean(levels == level) for level in (1, 2, 3)], [0.6, 0.3, 0.1], atol=0.02)
x = np.array([_values(travels, 'individuals', 'x', frame) for frame in range(1, 301)])
y = np.array([_values(travels, 'individuals', 'y', frame) for frame in range(1, 301)])
lengths, kept = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)), levels[1:]
means = [lengths[kept == level].mean() for level in (1, 2, 3)]
assert means[0] < means[1] < means[2]
assert np.all(lengths[kept == 1] < 3 * np.sqrt(2) + 1e-9)

with expect_error(ValidationError, 'probabilities of travel'):
    _run(ContainerMobilitySystem(n_individuals=2, travel=(0.5, 0.5)), 1)
