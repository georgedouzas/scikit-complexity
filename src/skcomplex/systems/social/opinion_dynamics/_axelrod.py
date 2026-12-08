"""Axelrod's system of the dissemination of culture on a lattice."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet
from scipy import ndimage

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import AnyArray, IntArray, Observable, Role, check_random_state
from ._random_pairs import NeighborhoodsInteraction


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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import VillageElement
        >>> VillageElement('villages', culture=0, n_members=4).n_members
        4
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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import cultural_traits
        >>> cultural_traits(7, 3, 2).tolist()
        [1, 1, 1]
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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import CulturalInfluenceInteraction
        >>> CulturalInfluenceInteraction('influence', target='villages', traits=3).traits
        3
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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import largest_region
        >>> largest_region([(0, 0), (1, 0), (0, 1), (1, 1)], [1, 1, 2, 3], 2, 2)
        0.5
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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import culture_observables
        >>> [item.label for item in culture_observables(5, 4)]
        ['largest_region', 'cultures']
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

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.social.opinion_dynamics import AxelrodSystem
        >>> AxelrodSystem(shape=(5, 4), random_state=0).prepare().system_.elements[0].n_members
        20
    """

    _horizon = 200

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
