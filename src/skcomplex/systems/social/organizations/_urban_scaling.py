"""The gravity system of urban scaling, pair interactions summed over a city."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, ConstraintLaw
from ....core.components.laws.utils import neighbors
from ....core.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state


class CityResidentElement(Element):
    """Resident of a city, who stays at a position.

    Args:
        label:
            The label of the resident or the group.

        x:
            The position along the first axis of the city.

        y:
            The position along the second axis of the city.

        contacts:
            The initial guess of the sum of the interactions with the others, which the equation replaces.

        n_members:
            The number of residents, or `None` for one.

        space:
            The plane of the city, whose axes `x` and `y` place the residents, or `None` for none.

    Examples:
        >>> from skcomplex.systems.social.organizations import CityResidentElement
        >>> CityResidentElement('resident', x=1.0, y=2.0).y
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: npt.ArrayLike = 0.0,
        y: npt.ArrayLike = 0.0,
        contacts: npt.ArrayLike = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.y = y
        self.contacts = contacts


class GravityContactInteraction(Interaction):
    """Contacts of every resident.

    They are the sum of `r^-gamma` over the others within a reach.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of residents.

        reach:
            The largest distance of a contact, which the diameter of a city covers.

        gamma:
            The decay exponent of an interaction with the distance.

    Examples:
        >>> from skcomplex.systems.social.organizations import GravityContactInteraction
        >>> GravityContactInteraction('contact', target='residents', reach=30.0, gamma=1.5).gamma
        1.5
    """

    _law_classes = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        reach: float,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.reach = reach
        self.gamma = gamma

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the equation of the contacts of a resident.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        dx, dy = s.target.other.x - s.target.x, s.target.other.y - s.target.y
        contacts = neighbors(
            (dx**2 + dy**2) ** (-s.gamma / 2),
            neighborhood=Neighborhood('radius', {'radius': self.reach}),
        )
        self.laws_: list[BaseLaw] = [ConstraintLaw(s.target.contacts == contacts, target=s.target.contacts)]


class GravityUrbanScalingSystem(BaseSystem):
    """The residents of a city at uniform positions in a disc.

    Each resident interacts with the others as `r^-gamma`. The disc has the area `N^alpha`, so the total interaction of
    a city grows as `N^(2 - alpha gamma / 2)` for `gamma < 2`, which with the population dimension `D_P = 2 / alpha` is
    the exponent `2 - gamma / D_P` of Ribeiro and Netto (2024 §4). A `sweep` varies `population` and fits the exponent
    with `scaling(kind='power')`. The system has the positions `residents.x` and `residents.y`, the states
    `residents.contacts`, and the observable
    `total_contacts` of the catalog, which a run passes in `observables`.

    Args:
        population:
            The number of residents `N`.

        alpha:
            The exponent of the area of the city with its population.

        gamma:
            The decay exponent of an interaction with the distance.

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
        - Ribeiro and Netto 2024, arXiv 2404.02642
        - Ribeiro et al. 2017

    Examples:
        >>> from skcomplex.systems.social.organizations import GravityUrbanScalingSystem
        >>> GravityUrbanScalingSystem(population=100, random_state=0).prepare().system_.elements[0].n_members
        100
    """

    _topics = ('urban scaling', 'gravity system', 'static', 'allometry')

    def __init__(
        self,
        *,
        population: int = 400,
        alpha: float = 1.0,
        gamma: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('total_contacts', group='residents', variable='contacts', kind='sum'),
        ),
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
        self.population = population
        self.alpha = alpha
        self.gamma = gamma

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        radius = np.sqrt(self.population**self.alpha / np.pi)
        rng = check_random_state(self.random_state)
        distances = radius * np.sqrt(rng.uniform(size=self.population))
        angles = rng.uniform(0.0, 2 * np.pi, self.population)
        positions = radius + distances[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
        space = ContinuousSpace(extent=[2.0 * radius, 2.0 * radius])
        residents = CityResidentElement(
            'residents',
            x=positions[:, 0],
            y=positions[:, 1],
            n_members=self.population,
            space=space,
        )
        contact = GravityContactInteraction('contact', target='residents', reach=2.0 * radius, gamma=self.gamma)
        return System(self.label, elements=[residents], interactions=[contact], space=space)
