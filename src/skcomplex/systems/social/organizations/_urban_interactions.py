"""Urban scaling of interactions: a city grown by hyperbolic distance.

Its residents meet their neighbours.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import exp, ln, oo, pi, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import draw, logistic, neighbors, where
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state

MEETINGS_VISUAL = ('sites', {'states': ['meetings']})
SMALLEST_ANGLE = 1e-12
MIN_EXPONENT = 2.0


class CityDwellerElement(Element):
    """Resident of a growing city.

    It holds an angle of similarity, an age, and the meetings of the last step.

    Args:
        label:
            The label of the group.

        angle:
            The angle of the resident on the circle, its similarity coordinate.

        age:
            The number of steps since the resident joined.

        degree:
            The number of neighbours of the resident at the start of the last step.

        meetings:
            The number of neighbours the resident met in the last step.

        space:
            The network whose nodes hold the residents, or `None` for one resident.

    Examples:
        >>> from skcomplex.systems.social.organizations import CityDwellerElement
        >>> CityDwellerElement('residents', angle=1.5).angle
        1.5
    """

    _visual = MEETINGS_VISUAL

    def __init__(
        self,
        label: str,
        *,
        angle: object = 0.0,
        age: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        degree: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        meetings: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.angle = angle
        self.age = age
        self.degree = degree
        self.meetings = meetings


class UrbanScalingInteractionsSystem(BaseSystem):
    """A city that grows by residents and internal links.

    Its meetings grow faster than its population. Every step a resident joins at a uniform angle and adds `edges` links
    to residents drawn in proportion to the Fermi-Dirac probability of their hyperbolic distance, as in
    popularity-similarity growth (Papadopoulos et al. 2012). Every resident also adds an internal link with the
    probability `internal` per step, toward the same weight, so the links per step and the mean degree grow with the
    size. This rate per resident is the assumption of this system, since Papadopoulos et al. (2015) add a fixed number
    of internal links per step and keep the mean degree constant. Every resident meets each neighbour with the
    probability `meeting` per step. The growth and the internal links stop when the city holds `population` residents,
    so one run time reaches every size. A `sweep` varies `population`, and `scaling(kind='allometric')` fits the
    exponent of the meetings, which Ribeiro and Netto (2024) review near 1.15 for socioeconomic quantities, and which
    the rate `internal` sets here.

    The system has the groups `residents` and `links`, the states `residents.angle`, `residents.age`,
    `residents.degree`, and `residents.meetings`, and the observable `total_meetings` of the catalog, which a run passes
    in `observables`.

    `simulate()` runs to time 297 by default, in frames at the default spacing of its form.

    Args:
        population:
            The number of residents the city holds room for.

        edges:
            The number of links of every new resident, and one less than the residents of the complete seed city.

        internal:
            The probability per step that a resident adds an internal link.

        meeting:
            The probability per step that a resident meets one neighbour.

        exponent:
            The exponent of the distribution of the links of the growth without internal links, above 2.

        temperature:
            The temperature of the network, between 0 and 1.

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

    Raises:
        ValidationError:
            The exponent is not above 2, or the temperature is not between 0 and 1.

    References:
        - Ribeiro and Netto 2024, arXiv 2404.02642
        - Papadopoulos et al. 2012, arXiv 1106.0286
        - Papadopoulos et al. 2015

    Examples:
        >>> from skcomplex.systems.social.organizations import UrbanScalingInteractionsSystem
        >>> trajectory = UrbanScalingInteractionsSystem(
        ...     population=13, internal=0.0, random_state=0).prepare().simulate(horizon=10)
        >>> int(trajectory.get_network(-1).sources.size)
        23
    """

    _horizon = 297

    _topics = ('urban scaling', 'network', 'growth', 'hyperbolic', 'allometry')

    def __init__(
        self,
        *,
        population: int = 300,
        edges: int = 2,
        internal: float = 0.002,
        meeting: float = 0.5,
        exponent: float = 2.5,
        temperature: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('total_meetings', group='residents', variable='meetings', kind='sum'),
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
        self.edges = edges
        self.internal = internal
        self.meeting = meeting
        self.exponent = exponent
        self.temperature = temperature

    @staticmethod
    def _get_closeness(node: SimpleNamespace, arrivals: int, edges: int, fading: float, temperature: float) -> object:
        """Return the Fermi-Dirac probability of the hyperbolic distance of a candidate.

        The distance is from the source of an edge.
        """
        now = node.t + arrivals
        radius = 2 * ln(now)
        first = fading * 2 * ln(now - node.age) + (1 - fading) * radius
        second = fading * 2 * ln(now - node.source.age) + (1 - fading) * radius
        angle = pi - abs(pi - abs(node.angle - node.source.angle))
        distance = first + second + 2 * ln(angle / 2 + SMALLEST_ANGLE)
        spread = (
            2 * temperature * (1 - exp(-(1 - fading) * radius / 2)) / (sin(temperature * pi) * edges * (1 - fading))
        )
        return 1 - logistic(distance, radius - 2 * ln(spread), 2 * temperature)

    def _check(self) -> None:
        """Raise an error for a degree exponent or a temperature the growth cannot take.

        Raises:
            ValidationError:
                The exponent is not above 2, or the temperature is not between 0 and 1.
        """
        super()._check()
        name = type(self).__name__
        if self.exponent <= MIN_EXPONENT:
            error_msg = f'The exponent of {name} is {self.exponent!r}. Give an exponent above {MIN_EXPONENT}.'
            raise ValidationError(error_msg)
        if not 0 < self.temperature < 1:
            error_msg = f'The temperature of {name} is {self.temperature!r}. Give a temperature between 0 and 1.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        seed_nodes = self.edges + 1
        fading = 1 / (self.exponent - 1)
        arrivals = seed_nodes + 1

        def closeness(node: SimpleNamespace) -> object:
            return self._get_closeness(node, arrivals, self.edges, fading, self.temperature)

        angles = check_random_state(self.random_state).uniform(0.0, 2 * np.pi, seed_nodes)
        ages = np.arange(seed_nodes - 1, -1, -1, dtype=float)
        space = NetworkSpace(nx.complete_graph(seed_nodes))
        residents = CityDwellerElement('residents', age=ages.tolist(), angle=angles.tolist(), space=space)
        links = Element('links', space=space, on='edges')
        arrival = {
            'edges': self.edges,
            'toward': closeness,
            'values': (('angle', lambda rng: rng.uniform(0.0, 2 * np.pi)),),
        }
        growth = Interaction(
            'growth',
            params={'population': self.population},
            laws=lambda s: [
                UpdateLaw(
                    None,
                    where(s.t < s.population - seed_nodes, 1, 0),
                    request='add-node',
                    request_params=arrival,
                ),
            ],
        )
        bridge = {'toward': closeness}
        bridging = Interaction(
            'bridging',
            roles={'target': 'residents'},
            params={'internal': self.internal},
            laws=lambda s: [
                UpdateLaw(
                    None,
                    where(s.t < s.growth.population - seed_nodes, s.internal, 0),
                    request='add-edge',
                    request_params=bridge,
                ),
            ],
        )
        ageing = Interaction(
            'ageing',
            roles={'target': 'residents'},
            laws=lambda s: [UpdateLaw(s.target.age, s.target.age + 1)],
        )
        degree = Interaction(
            'degree',
            roles={'target': 'residents'},
            laws=lambda s: [UpdateLaw(s.target.degree, neighbors(1))],
        )
        meetings = Interaction(
            'meetings',
            roles={'target': 'residents'},
            params={'meeting': self.meeting},
            laws=lambda s: [UpdateLaw(s.target.meetings, draw('meet', 'binom', n=s.target.degree, p=s.meeting))],
        )
        return System(
            self.label,
            elements=[residents, links],
            interactions=[growth, bridging, ageing, degree, meetings],
            space=space,
        )
