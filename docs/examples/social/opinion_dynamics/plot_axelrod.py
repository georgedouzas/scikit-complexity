"""
# Axelrod culture dissemination

Villages on a lattice hold cultures of `F` features with `q` possible traits each. Neighbours who share more features
are more likely to interact, and an interaction makes them share one more. With few traits the whole lattice converges
to one culture, while with many traits neighbours too often share nothing and the lattice freezes into a mosaic of
small cultural regions.
"""

# %%
# A 20 by 20 lattice of villages with `F = 3` features and `q = 5` traits starts from random cultures. Every step,
# each village picks a random one of its four neighbours and, with probability equal to the fraction of features they
# share, copies one trait on which they differ. The default view colours the villages by their culture code.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet
from scipy import ndimage

from shared.checks import check_system
from shared.social.opinion_dynamics import NeighborhoodsInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import AnyArray, IntArray, Observable, Role, check_random_state


class VillageView(AgentViewProtocol, Protocol):
    """View of a village of the Axelrod culture system, with its `culture`."""

    culture: float


class VillageElement(Element):
    """Village of Axelrod's system, with a culture of `F` features of `q` traits each.

    The culture is stored as one integer, and the influence holds the numbers `F` and `q`.

    Args:
        label:
            The label of the agent or group.

        culture:
            The culture code, the traits of the features as the digits of a number in base `q`.

        x:
            The column of the cell of the village on a lattice, one per village or shared.

        y:
            The row of the cell of the village on a lattice, one per village or shared.

        n_members:
            The number of villages, or `None` for one.

        space:
            The lattice the villages live on, whose axes `x` and `y` make `x` and `y` their cell, or `None`.
    """

    _visual = ('agents', {'color_by': 'culture'})

    def __init__(
        self,
        label: str,
        *,
        culture: Annotated[object, NN] = 0,
        x: object = 0,
        y: object = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.culture = culture
        self.x = x
        self.y = y


def cultural_traits(culture: float, features: int, traits: int) -> IntArray:
    """Return the traits of a culture vector stored as one integer.

    They are its digits in base `q`.

    Args:
        culture:
            The integer code of the culture vector.

        features:
            The number of features `F`.

        traits:
            The number of traits `q` of every feature.

    Returns:
        traits:
            The trait of every feature, the first feature first.
    """
    return (int(culture) // traits ** np.arange(features, dtype=np.int64)) % traits


class CulturalInfluenceInteraction(NeighborhoodsInteraction):
    """Cultural influence of Axelrod's system.

    Every step every village, in random order, picks a random neighbour and, with probability equal to the fraction of
    features they share, copies the trait of one feature on which they differ.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of villages.

        phase:
            The phase of the step the influence runs in, or `None` for the default phase.

        features:
            The number of features `F`.

        traits:
            The number of traits `q` of every feature.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        phase: str | None = None,
        features: Annotated[int, RealSet.open(0, oo)] = 5,
        traits: Annotated[int, RealSet.open(0, oo)] = 10,
    ) -> None:
        super().__init__(label, target=target, phase=phase)
        self.features = features
        self.traits = traits

    def _act_on(self, members: list[AgentViewProtocol], system: SystemView) -> None:
        """Copy one differing trait of a random neighbour.

        The probability is equal to the cultural overlap.

        Args:
            members:
                The village, followed by its neighbours.

            system:
                The system view of the rule.
        """
        agent, *neighbors = cast(list[VillageView], members)
        if not neighbors:
            return
        neighbor = neighbors[int(system.random_state.integers(len(neighbors)))]
        features, traits = int(system.get_parameter('features')), int(system.get_parameter('traits'))
        own = cultural_traits(agent.culture, features, traits)
        other = cultural_traits(neighbor.culture, features, traits)
        different = np.flatnonzero(own != other)
        if len(different) and system.random_state.random() < 1 - len(different) / features:
            feature = int(different[int(system.random_state.integers(len(different)))])
            agent.culture += float((int(other[feature]) - int(own[feature])) * traits**feature)


def largest_region(locations: npt.ArrayLike, cultures: npt.ArrayLike, width: int, height: int) -> float:
    """Return the fraction of the cells in the largest connected region of one culture.

    Args:
        locations:
            The cell of every agent, one `(x, y)` row per agent.

        cultures:
            The culture code of every agent.

        width:
            The number of columns of the grid.

        height:
            The number of rows of the grid.

    Returns:
        fraction:
            The size of the largest region of adjacent cells with the same culture over the number of cells.
    """
    cells = np.asarray(locations, dtype=np.int64).reshape(-1, 2)
    grid = np.full((width, height), -1.0)
    grid[cells[:, 0], cells[:, 1]] = np.asarray(cultures, dtype=float)
    largest = 0
    for culture in np.unique(grid[grid >= 0]):
        labels, count = ndimage.label(grid == culture)
        if count:
            largest = max(largest, int(np.bincount(labels.ravel())[1:].max()))
    return largest / (width * height)


def _count_cultures(cultures: AnyArray) -> int:
    """Return the number of distinct cultures."""
    return len(np.unique(cultures))


def culture_observables(width: int, height: int) -> list[Observable]:
    """Return the share of the largest cultural region and the number of cultures.

    They are read from a full grid of villages.

    Args:
        width:
            The number of columns of the grid.

        height:
            The number of rows of the grid.

    Returns:
        observables:
            The observables `largest_region` and `cultures`, each reducing the cultures of the group `villages`.
    """
    locations = [(x, y) for x in range(width) for y in range(height)]
    region = partial(largest_region, locations, width=width, height=height)
    return [
        Observable('largest_region', group='villages', variable='culture', kind=region),
        Observable('cultures', group='villages', variable='culture', kind=_count_cultures),
    ]


class AxelrodSystem(BaseSystem):
    """Axelrod's culture dissemination system on a full grid.

    The grid has von Neumann neighbourhoods. Every village starts with random traits. For few traits per feature the
    villages converge to one culture, and for many traits they freeze into many small cultural regions, an
    order-disorder transition at a critical `q`. The system has the group `villages` and the influence `influence`.
    `culture_observables` gives the share of the largest cultural region and the number of cultures.

    Args:
        shape:
            The number of columns and rows of the grid.

        features:
            The number of cultural features `F`.

        traits:
            The number of traits `q` of every feature.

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
        - Axelrod 1997
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('culture', 'agents', 'grid', 'social influence', 'phase transition')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        features: int = 5,
        traits: int = 10,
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
        self.features = features
        self.traits = traits

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        size = self.shape[0] * self.shape[1]
        digits = rng.integers(self.traits, size=(size, self.features))
        cultures = (digits * self.traits ** np.arange(self.features)).sum(axis=1).astype(float)
        columns, rows = np.divmod(np.arange(size), self.shape[1])
        villages = VillageElement(
            'villages',
            culture=cultures,
            x=columns,
            y=rows,
            n_members=size,
            space=LatticeSpace((self.shape[0], self.shape[1]), boundary='fixed', metric='manhattan', capacity=1),
        )
        system = System(
            self.label,
            elements=[villages],
            interactions=[
                CulturalInfluenceInteraction(
                    'influence',
                    target='villages',
                    features=self.features,
                    traits=self.traits,
                ),
            ],
        )
        if self.observables:
            return system
        return system.set_params(observables=tuple(culture_observables(self.shape[0], self.shape[1])))


SYSTEM = 'axelrod'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
system = AxelrodSystem(shape=(20, 20), features=3, traits=5, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=150)

# %%
# Order-disorder transition
# -------------------------
# Castellano, Marsili, and Vespignani found that the share of the largest cultural region in the absorbing state drops
# from nearly one to nearly zero as `q` crosses a critical value `q_c`, which grows with `F`. On a small lattice the
# drop is smoothed, but the final share of the largest region for `F = 3` should fall from most of the lattice at
# small `q` to a few percent at large `q`.

traits = [2, 4, 8, 16, 32]
shares = []
for q in traits:
    run = AxelrodSystem(shape=(8, 8), features=3, traits=q, random_state=0).prepare().simulate(horizon=300)
    shares.append(run.get_values('largest_region')[-1])
fig, (series, transition) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('largest_region'))
series.set_xlabel('step')
series.set_ylabel('share of the largest region')
series.set_title('Growth of the largest region, F = 3, q = 5')
transition.semilogx(traits, shares, 'o-')
transition.set_xticks(traits, [str(q) for q in traits])
transition.set_ylim(0, 1.05)
transition.set_xlabel('traits per feature q')
transition.set_ylabel('final share of the largest region')
transition.set_title('Order for few traits, disorder for many (8 by 8)')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and few traits give one culture and many traits frozen
# regions.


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


check_system(AxelrodSystem(shape=(20, 20), features=3, traits=5, random_state=0))

# For few traits one culture spans most of the lattice, and for many traits small regions freeze.
regions = {}
for traits in (2, 50):
    system = AxelrodSystem(shape=(8, 8), features=3, traits=traits, random_state=0).prepare().system_
    trajectory = (
        system.set_params(random_state=0, observables=culture_observables(8, 8)).prepare().simulate(horizon=300)
    )
    regions[traits] = trajectory.get_values('largest_region')[-1]
assert regions[2] > 0.5
assert regions[50] < 0.1

# Culture codes decode into base-`q` digits, and regions are connected cells of one culture.
assert cultural_traits(2 + 3 * 5, 2, 5).tolist() == [2, 3]
assert largest_region([(0, 0), (1, 0), (0, 1), (1, 1)], [4, 7, 7, 4], 2, 2) == 0.25

# The influence holds `F` and `q`.
system = AxelrodSystem(shape=(5, 5), random_state=0).prepare().system_
assert (system.get_params()['influence__features'], system.get_params()['influence__traits']) == (5, 10)
system.elements[0].set_params(culture=np.arange(25.0) % 10)
trajectory = _run(system.set_params(influence__features=1), 5)
assert np.array_equal(_values(trajectory, 'villages', 'culture'), np.arange(25.0) % 10)

# The observables of an instance are those that `simulate` records.
system = AxelrodSystem(shape=(4, 4), random_state=0).prepare()
trajectory = system.simulate(horizon=1)
assert system.observables_
assert all(len(trajectory.get_values(spec.label)) == len(trajectory.times) for spec in system.observables_)
