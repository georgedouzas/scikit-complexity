"""
# Pair formation SIS

People hold a fixed number of sexual partners and replace a partner as soon as a partnership ends. With the same
infection pressure and the same rate of new partners, concurrent partnerships keep more people infected than serial
monogamy, because the infection passes on before the partnership that brought it ends.
"""

# %%
# The example builds `PairFormationSISSystem` with three concurrent partners per person, run by the Gillespie solver.
# The observer saves every frame with the default blueprint, whose primary view is the network of current partnerships,
# with the infected people bright, as partnerships dissolve and form.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from shared.biology.networks import HostElement, SpreadingInteraction
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import edge
from skcomplex.components.spaces import CellSpace, NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, check_random_state


class PersonElement(HostElement):
    """Person of a partnership network, drawn by whether it is infected."""

    _visual = ('sites', {'states': ['i'], 'low': 0, 'high': 1})


class PartnershipEdgeElement(Element):
    """Partnership between two people, hidden from the drawing."""

    _visual = ('sites', {'states': []})


class PairFormationSISSystem(BaseSystem):
    """The SIS epidemic on partnerships that dissolve and are replaced at once.

    Every person keeps `k` partners at any time, on a random regular network. A partnership dissolves at the rate
    `sigma`, and the person who keeps it finds a new partner at once, at random. An infectious person infects a
    susceptible partner at the rate `beta` and recovers at the rate `gamma`. By default the infection pressure `k beta`
    and the rate `k sigma` of new partners per person are held fixed at `pressure` and `turnover`, so `k = 1` is serial
    monogamy and a larger `k` is concurrency at the same contact rate. Concurrency lets the infection pass on before the
    partnership that brought it ends, so the epidemic grows faster and reaches more people. The system has the states
    `people.i` of the variable group `people` on the nodes and the variable group `partnerships` on the edges.

    Args:
        n_people:
            The number of people, even when `k` is odd.

        k:
            The number of concurrent partners of every person.

        beta:
            The infection rate per partnership, or `None` for `pressure / k`.

        gamma:
            The recovery rate.

        sigma:
            The dissolution rate of a partnership, or `None` for `turnover / k`.

        pressure:
            The infection pressure of a person whose partners are all infectious, used when `beta` is `None`.

        turnover:
            The rate of new partners per person, used when `sigma` is `None`.

        infected:
            The initial share of infectious people.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the network and of the initial infections.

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
        - Morris and Kretzschmar 1997
        - Masuda, Miller, and Holme 2021
    """

    _topics = ('concurrency', 'partnerships', 'temporal network', 'sis', 'jumps')

    def __init__(
        self,
        *,
        n_people: int = 400,
        k: int = 2,
        beta: float | None = None,
        gamma: float = 0.5,
        sigma: float | None = None,
        pressure: float = 1.5,
        turnover: float = 2.0,
        infected: float = 0.05,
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
        self.n_people = n_people
        self.k = k
        self.beta = beta
        self.gamma = gamma
        self.sigma = sigma
        self.pressure = pressure
        self.turnover = turnover
        self.infected = infected

    def _build_system(self) -> System:
        """Return the system of the SIS epidemic on partnerships that are replaced at once."""
        beta = self.beta
        sigma = self.sigma
        beta = self.pressure / self.k if beta is None else beta
        sigma = self.turnover / self.k if sigma is None else sigma
        space = NetworkSpace(nx.random_regular_graph(self.k, self.n_people, seed=self.random_state))
        initial = (check_random_state(self.random_state).random(self.n_people) < self.infected).astype(float)
        people = PersonElement('people', i=initial, space=space)
        partnerships = PartnershipEdgeElement('partnerships', space=space.get_cells('edges'))
        return System(
            self.label,
            components=[
                people,
                partnerships,
                SpreadingInteraction('spreading', target='people', state='i', beta=beta, gamma=self.gamma),
                Interaction(
                    'dissolution',
                    space=CellSpace(kind='edges'),
                    laws=lambda s: [
                        DynamicLaw(
                            jumps={
                                'rewire': {
                                    'frequency': sigma,
                                    'change': {
                                        edge(
                                            s.get_value('people', at='source'),
                                            s.get_value('people', at='target'),
                                        ): -1,
                                        edge(s.get_value('people', at='source'), s.get_value('people', at='j')): 1,
                                    },
                                },
                            },
                        ),
                    ],
                ),
            ],
        )


SYSTEM = 'pair_formation_sis'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    PairFormationSISSystem(n_people=200, k=3, random_state=1)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(61) * 0.5)
)

# %%
# Prevalence and concurrency
# --------------------------
# At a fixed infection pressure `k beta` and a fixed rate of new partners `k sigma`, the prevalence should rise with
# the number `k` of concurrent partners.

fig, ax = plt.subplots(figsize=(7, 4.5))
for k in (1, 2, 4):
    run = PairFormationSISSystem(n_people=300, k=k, random_state=0).prepare().simulate(horizon=np.arange(61) * 0.5)
    ax.plot(run.times, run.get_values('people.i').mean(axis=1), label=f'k = {k}')
ax.plot(trajectory.times, trajectory.get_values('people.i').mean(axis=1), ':', label='run above')
ax.set_xlabel('time')
ax.set_ylabel('prevalence')
ax.set_title('Concurrency raises the prevalence at a fixed contact rate')
ax.set_ylim(0, 1)
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and concurrent partners at the same contact rate keep more
# people infected than serial monogamy.


def _prevalence(k):
    """Return the late prevalence of two seeded runs with `k` concurrent partners."""
    runs = []
    for seed in range(2):
        run = (
            PairFormationSISSystem(n_people=300, k=k, random_state=seed)
            .prepare()
            .system_.set_params(random_state=seed)
            .prepare()
            .simulate(horizon=np.arange(51) * 0.5)
        )
        runs.append(run.get_values('people.i')[20:].mean())
    return float(np.mean(runs))


check_system(PairFormationSISSystem(n_people=200, k=3, random_state=1))
assert _prevalence(4) > _prevalence(1) + 0.03
