"""
# Exploration and preferential return

Song and coauthors model human mobility by exploration and preferential return, the baseline of the container model. At
every displacement an individual explores a new place with a probability that decays with the number of places it knows,
at a distance from a power law, and otherwise returns to a known place in proportion to its past visits.
"""

# %%
# Ten individuals make 500 displacements each with `rho = 0.6` and `gamma = 0.21`. The default blueprint shows their
# positions and the number of distinct places they know.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.social.organizations import ExplorerElement, ExplorerView
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class ExplorationInteraction(Interaction):
    """Exploration and preferential return of Song and coauthors.

    There is one displacement per individual and step. An individual who has visited `S` distinct locations explores a
    new one with the probability `rho S^-gamma`, at a distance drawn from the power law `P(r) ~ r^-beta` above
    `least_jump` in a uniform direction, and otherwise returns to a visited location with the probability proportional
    to its number of visits.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of individuals.

        rho:
            The factor `rho` of the probability of exploring.

        gamma:
            The exponent `gamma` of the decay of the probability of exploring.

        beta:
            The exponent `beta` of the power law of the jump lengths, above 1.

        least_jump:
            The least jump length.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        rho: Annotated[float, RealSet.closed(0, 1)] = 0.6,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.21,
        beta: Annotated[float, RealSet.open(1, oo)] = 1.55,
        least_jump: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.rho = rho
        self.gamma = gamma
        self.beta = beta
        self.least_jump = least_jump

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the displacement rule.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._move)]

    def _move(self, system: SystemView) -> None:
        """Displace every individual once, to a new location or back to a visited one.

        Args:
            system:
                The system.
        """
        rng = system.random_state
        memory = system.storage
        for individual in cast(list[ExplorerView], system.get_agents(self.target)):
            places = memory.setdefault(f'places {individual.id}', [(individual.x, individual.y)])
            visits = memory.setdefault(f'visits {individual.id}', [1.0])
            if not isinstance(places, list) or not isinstance(visits, list):
                continue
            if rng.random() < self.rho * len(places) ** -self.gamma:
                length = self.least_jump * (1 - rng.random()) ** (-1 / (self.beta - 1))
                angle = 2 * np.pi * rng.random()
                place = (individual.x + length * np.cos(angle), individual.y + length * np.sin(angle))
                places.append(place)
                visits.append(1.0)
            else:
                weights = np.asarray(visits)
                index = int(rng.choice(len(places), p=weights / weights.sum()))
                visits[index] += 1.0
                place = places[index]
            individual.x, individual.y = float(place[0]), float(place[1])
            individual.distinct = float(len(places))


class ExplorationPreferentialReturnSystem(BaseSystem):
    """The exploration and preferential return model of human mobility.

    The model is that of Song and coauthors. At every displacement an individual who has visited `S` distinct locations
    explores a new place with the probability `rho S^-gamma`, at a distance drawn from the power law `P(r) ~ r^-beta`,
    and otherwise returns to a visited location chosen in proportion to its number of visits (arXiv 2109.07381 Methods,
    the baseline of Fig. 2). The number of distinct locations grows as `n^(1 / (1 + gamma))` after `n` displacements,
    and the visits of the locations follow Zipf's law. The defaults `rho = 0.6` and `gamma = 0.21` are the values of
    Song and coauthors, and every individual starts at the origin.

    The system has the group `individuals`.

    Args:
        n_individuals:
            The number of individuals.

        rho:
            The factor `rho` of the probability of exploring.

        gamma:
            The exponent `gamma` of the decay of the probability of exploring.

        beta:
            The exponent `beta` of the power law of the jump lengths, above 1.

        least_jump:
            The least jump length.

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
        - Song, Koren, Wang, and Barabási 2010
        - Alessandretti, Aslak, and Lehmann 2020
    """

    _topics = ('agents', 'human mobility', 'exploration', 'preferential return')

    def __init__(
        self,
        *,
        n_individuals: int = 10,
        rho: float = 0.6,
        gamma: float = 0.21,
        beta: float = 1.55,
        least_jump: float = 1.0,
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
        self.rho = rho
        self.gamma = gamma
        self.beta = beta
        self.least_jump = least_jump

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        individuals = ExplorerElement('individuals', n_members=self.n_individuals)
        displacement = ExplorationInteraction(
            'displacement',
            target='individuals',
            rho=self.rho,
            gamma=self.gamma,
            beta=self.beta,
            least_jump=self.least_jump,
        )
        return System(self.label, elements=[individuals], interactions=[displacement])


SYSTEM = 'exploration_preferential_return'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = ExplorationPreferentialReturnSystem(random_state=0).prepare().simulate(horizon=500, observers=[observer])

# %%
# Sublinear exploration
# ---------------------
# The number of distinct places should grow as `n^(1 / (1 + gamma))`, a slope of 0.83 on logarithmic axes, and a
# trajectory should return again and again to a few places.

steps = np.arange(1, len(trajectory.times))
distinct = [np.mean(trajectory.get_agents('individuals', frame).values['distinct']) for frame in steps]
x = [trajectory.get_agents('individuals', frame).values['x'][0] for frame in steps]
y = [trajectory.get_agents('individuals', frame).values['y'][0] for frame in steps]
fig, (growth, path) = plt.subplots(1, 2, figsize=(10, 4))
growth.loglog(steps, distinct, label='simulation')
growth.loglog(steps, distinct[-1] * (steps / steps[-1]) ** (1 / 1.21), ':', color='black', label='slope 1 / 1.21')
growth.set_xlabel('displacements')
growth.set_ylabel('distinct places')
growth.set_title('Exploration slows down')
growth.legend()
path.plot(x, y, '.-', linewidth=0.3, markersize=3)
path.set_xlabel('x')
path.set_ylabel('y')
path.set_title('One trajectory')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the number of distinct locations grows as
# `n^(1 / (1 + gamma))` with the displacements.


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


check_system(ExplorationPreferentialReturnSystem(random_state=0))

explored = _run(ExplorationPreferentialReturnSystem(n_individuals=50), 500)
early, late = (np.mean(_values(explored, 'individuals', 'distinct', frame)) for frame in (50, 500))
assert abs(np.log(late / early) / np.log(10) - 1 / 1.21) <= 0.08
