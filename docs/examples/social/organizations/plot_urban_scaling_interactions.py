"""
# Urban scaling of interactions

A city grows by residents who link to residents close to them in hyperbolic space, and its residents also add links
among themselves at a fixed rate per resident. The links per resident therefore grow with the size of the city, and the
meetings of a city grow faster than its population, the superlinear scaling of socioeconomic quantities that Ribeiro and
Netto review near the exponent 1.15.
"""

# %%
# The city grows to 300 residents, one per step, and every resident meets each neighbour with probability one half per
# step. The view draws the residents by their meetings of the step.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import exp, ln, oo, pi, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.analysis import scaling
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, edge, logistic, neighbors, where
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.experiments import sweep
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state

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
    """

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
        """Return the components built from the model constants."""
        seed_nodes = self.edges + 1
        fading = 1 / (self.exponent - 1)
        arrivals = seed_nodes + 1

        def closeness(s: SimpleNamespace, start: SimpleNamespace) -> object:
            source = SimpleNamespace(age=start.age, angle=start.angle)
            candidate = SimpleNamespace(
                t=s.get_value('time'),
                age=s.get_value('residents.age', at='j'),
                angle=s.get_value('residents.angle', at='j'),
                source=source,
            )
            return self._get_closeness(candidate, arrivals, self.edges, fading, self.temperature)

        angles = check_random_state(self.random_state).uniform(0.0, 2 * np.pi, seed_nodes)
        ages = np.arange(seed_nodes - 1, -1, -1, dtype=float)
        space = NetworkSpace(nx.complete_graph(seed_nodes))
        residents = CityDwellerElement('residents', age=ages.tolist(), angle=angles.tolist(), space=space)
        links = Element('links', space=space.get_cells('edges'))

        def arrive(s: SimpleNamespace) -> dict:
            return {
                'probability': where(s.get_value('time') < s.get_value('population') - seed_nodes, 1, 0),
                'change': {edge(s.get_value('residents', at='created'), s.get_value('residents', at='j')): self.edges},
                'weight': closeness(s, s.get_value('residents', at='created')),
                'reset': {
                    s.get_value('residents.angle', at='created'): draw('angle', 'uniform', loc=0.0, scale=2 * np.pi),
                },
            }

        def bridge(s: SimpleNamespace) -> dict:
            return {
                'probability': where(
                    s.get_value('time') < s.get_value('growth').population - seed_nodes,
                    s.get_value('internal'),
                    0,
                ),
                'change': {edge(s.get_value('residents', at='i'), s.get_value('residents', at='j')): 1},
                'weight': closeness(s, s.get_value('residents', at='i')),
            }

        growth = Interaction(
            'growth',
            roles={'created': 'residents'},
            space=space.get_cells('pairs'),
            constants={'population': self.population},
            laws=lambda s: [DynamicLaw(jumps={'arrive': arrive(s)})],
        )
        bridging = Interaction(
            'bridging',
            space=space.get_cells('pairs'),
            constants={'internal': self.internal},
            laws=lambda s: [DynamicLaw(jumps={'bridge': bridge(s)})],
        )
        ageing = Interaction(
            'ageing',
            laws=lambda s: [DynamicLaw(target=s.get_value('residents.age'), update=s.get_value('residents.age') + 1)],
        )
        degree = Interaction(
            'degree',
            laws=lambda s: [DynamicLaw(target=s.get_value('residents.degree'), update=neighbors(1))],
        )
        meetings = Interaction(
            'meetings',
            constants={'meeting': self.meeting},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('residents.meetings'),
                    update=draw('meet', 'binom', n=s.get_value('residents.degree'), p=s.get_value('meeting')),
                ),
            ],
        )
        return System(
            self.label,
            components=[residents, links, growth, bridging, ageing, degree, meetings],
            space=space,
        )


SYSTEM = 'urban_scaling_interactions'

system = UrbanScalingInteractionsSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(horizon=297, observers=[observer])

# %%
# Meetings against the population
# -------------------------------
# A `sweep` varies the size of the city at three rates of internal links, and `scaling(kind='allometric')` fits
# the exponent of the meetings with a confidence interval. Without internal links the exponent stays near 1, and
# it rises with the rate of the internal links. This rate per resident is the assumption of this system, and it sets the
# exponent. Papadopoulos et al. (2015) add a fixed number of internal links per step, which keeps the mean degree
# constant.

sizes = [100, 200, 400, 800]
seeds = [0, 1]
rates = [0.0, 0.002, 0.005]
fig, ax = plt.subplots(figsize=(7, 4))
for rate in rates:
    bounds = {'population': sizes, 'internal': [rate], 'random_state': seeds}
    result = sweep(
        UrbanScalingInteractionsSystem(random_state=0),
        bounds,
        scoring={'meetings': 'total_meetings'},
        random_state=0,
        horizon=float(max(sizes)),
    )
    meetings = result['score_meetings']
    samples = dict(zip(sizes, meetings.reshape(len(sizes), len(seeds)), strict=True))
    fit = scaling(samples, kind='allometric', kind_params={'n_resamples': 500}, random_state=0)
    label = f'internal {rate}: exponent {fit.exponent:.2f} [{fit.interval[0]:.2f}, {fit.interval[1]:.2f}]'
    ax.loglog(sizes, [np.mean(samples[size]) for size in sizes], 'o-', label=label)
ax.set_xlabel('population N')
ax.set_ylabel('meetings per step')
ax.set_title('Internal links make the meetings grow faster than the population')
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the meetings scale superlinearly with internal links and
# linearly without, a city stops growing at its population and meets only its neighbours, and invalid settings
# are rejected.

SIZES = [100, 200, 400, 800]
SEEDS = [0, 1, 2]


def _fit(internal):
    """Return the allometric fit of the meetings of cities over a sweep of their size."""
    result = sweep(
        UrbanScalingInteractionsSystem,
        {'population': SIZES, 'internal': [internal], 'random_state': SEEDS},
        scoring={'meetings': 'total_meetings'},
        random_state=0,
        horizon=float(max(SIZES)),
    )
    meetings = result['score_meetings']
    samples = dict(zip(SIZES, meetings.reshape(len(SIZES), len(SEEDS)), strict=True))
    return scaling(samples, kind='allometric', kind_params={'n_resamples': 300}, random_state=0)


check_system(UrbanScalingInteractionsSystem(random_state=0))

superlinear = _fit(0.002)
assert superlinear.interval[0] > 1.0
assert abs(superlinear.exponent - 1.14) <= 0.05
assert abs(_fit(0.0).exponent - 1.0) <= 0.05

composite = UrbanScalingInteractionsSystem(population=30, internal=0.01, random_state=0).prepare().system_
grown = composite.set_params(random_state=0).prepare().simulate(horizon=40)
early, later = grown.get_network(27), grown.get_network(-1)
assert early.nodes.size == later.nodes.size == 30
assert early.sources.size == later.sources.size

composite = UrbanScalingInteractionsSystem(population=30, random_state=0).prepare().system_
assert composite.get_params()['growth__population'] == 30
smaller = composite.set_params(growth__population=20, random_state=0).prepare().simulate(horizon=30)
assert smaller.get_network(-1).nodes.size == 20

composite = UrbanScalingInteractionsSystem(population=30, random_state=0).prepare().system_
met = composite.set_params(random_state=0).prepare().simulate(horizon=30)
meetings = np.asarray(met.get_values('residents.meetings')[-1])
degree = np.asarray(met.get_values('residents.degree')[-2])
present = ~np.isnan(meetings) & ~np.isnan(degree)
assert present.sum() == 30
assert (meetings[present] <= degree[present]).all()
assert meetings[present].sum() > 0

for settings, message in (
    ({'exponent': 2.0}, 'exponent of UrbanScalingInteractionsSystem'),
    ({'temperature': 0.0}, 'temperature'),
    ({'temperature': 1.0}, 'temperature'),
):
    with expect_error(ValidationError, message):
        UrbanScalingInteractionsSystem(population=20, **settings).prepare()

params = UrbanScalingInteractionsSystem(population=20, random_state=0).prepare().system_.get_params()
assert {'bridging__internal', 'meetings__meeting'} <= set(params)
