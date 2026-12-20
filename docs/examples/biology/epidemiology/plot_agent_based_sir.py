"""
# Agent-based SIR

Five hundred people walk on a grid and infect those who share their cell. The epidemic grows, peaks, and burns out
like the SIR equations predict, but walking limits the contacts, so the outbreak is slower and smaller than for a
well-mixed population.
"""

# %%
# The example builds `AgentBasedSIRSystem` with five infected among 500 people on a 50 by 50 grid. The observer saves
# every step with the default blueprint, whose primary view shows the people on the grid.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.biology.epidemiology_agents import (
    HealthView,
    PersonView,
    count_held,
    get_initial_health,
    get_rule,
)
from shared.checks import check_system
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

SUSCEPTIBLE, EXPOSED, INFECTED, RECOVERED, DEAD = 0.0, 1.0, 2.0, 3.0, 4.0


class PersonElement(Element):
    """Person of the agent-based SIR system.

    The person has incubation, mortality, waning immunity, and lockdown.

    A `MovementInteraction` walks a living person to a neighbouring cell with probability `d`, or `lockdown_d` during
    the lockdown, which lasts `lockdown_length` steps from `lockdown_start`. Rules of the person, which
    `AgentBasedSIRSystem` adds with these parameters, move the health of the person. An infectious person infects,
    with probability `beta`, every susceptible person in its cell, who becomes exposed. An infectious person recovers
    with probability `gamma` or dies with probability `mu`, and a recovered person loses immunity with probability
    `alpha`. Health is 0 susceptible, 1 exposed, 2 infected, 3 recovered, or 4 dead.

    The incubation counts whole steps of residence in the exposed state: the step of the
    exposure counts as the first step in the exposed state, so a person exposed in step `n` becomes infectious at the
    end of step `n + incubation - 1`. The clock that the person kept before counted the step of the exposure only when
    the person acted after its infector in that step, so the onset now comes half a step earlier on average.

    Args:
        label:
            The label of the agent or group.

        health:
            The health state.

        values:
            Further values by name, such as the cells `x` and `y` or the node `node` of the members.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid or network the members live on, or `None`.
    """

    _visual = ('agents', {'color_by': 'health', 'color_range': (0.0, 4.0)})

    def __init__(
        self,
        label: str,
        *,
        health: Annotated[float | Array, NN] = SUSCEPTIBLE,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.health = health


class AgentBasedSIRSystem(BaseSystem):
    """People who walk on a grid and infect those in their cell.

    The basic system infects with probability `beta` and recovers with probability `gamma`. Its final size depends on
    `beta` and `gamma` separately, not only on their ratio, because walking limits the contacts. Mortality `mu`, waning
    immunity `alpha`, an incubation of `incubation` steps, and a lockdown that lowers the probability of moving to
    `lockdown_d` extend it. The system has the group `people`.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        people:
            The number of people.

        infected:
            The initial number of infected people.

        d:
            The probability of moving at every step.

        beta:
            The probability that an infectious person infects the susceptible persons of its cell.

        gamma:
            The probability of recovering at every step.

        mu:
            The probability of dying at every step of the infection.

        alpha:
            The probability of losing immunity at every step.

        incubation:
            The number of steps an infected person stays exposed before it becomes infectious, counting the step of
            the exposure.

        lockdown_start:
            The step at which the lockdown starts.

        lockdown_length:
            The number of steps of the lockdown, 0 for none.

        lockdown_d:
            The probability of moving during the lockdown.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial cells and infections.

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
        - Argun et al. 2021
        - Kermack and McKendrick 1927
    """

    _topics = ('compartments', 'agents', 'grid', 'lockdown', 'mortality')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (50, 50),
        people: int = 500,
        infected: int = 5,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.02,
        mu: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        incubation: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        lockdown_start: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        lockdown_length: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        lockdown_d: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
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
        self.people = people
        self.infected = infected
        self.d = d
        self.beta = beta
        self.gamma = gamma
        self.mu = mu
        self.alpha = alpha
        self.incubation = incubation
        self.lockdown_start = lockdown_start
        self.lockdown_length = lockdown_length
        self.lockdown_d = lockdown_d

    @staticmethod
    def _is_living_person(agent: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an agent is a living person.

        A living person walks.
        """
        return isinstance(agent, PersonView) and agent.health != DEAD

    @staticmethod
    def _get_person_step(agent: AgentViewProtocol, destination: object, system: SystemViewProtocol) -> float:
        """Return the probability that a person walks.

        The probability is `lockdown_d` during the lockdown and `d` otherwise.
        """
        if not isinstance(agent, PersonView) or not isinstance(system, SystemView):
            return 0.0
        start, length = system.get_parameter('lockdown_start'), system.get_parameter('lockdown_length')
        return system.get_parameter('lockdown_d' if start <= system.time < start + length else 'd')

    @staticmethod
    def _is_spreading(agent: PersonView, system: SystemView) -> bool:
        """Return whether an infectious person spreads in this step.

        The spread is drawn once per step with probability `beta`.

        The infection keeps the draw in its storage for the step, so the person infects every susceptible person of its
        cell or none of them.
        """
        record = system.storage.get(f'spreading.{agent.id}')
        if isinstance(record, tuple) and record[0] == system.time:
            return bool(record[1])
        spreads = bool(system.random_state.random() < system.get_parameter('beta'))
        system.storage[f'spreading.{agent.id}'] = (system.time, spreads)
        return spreads

    def _is_person_infected(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an infectious cellmate infects a susceptible person.

        The infectious person shares the cell of the susceptible person, and the infection happens in this step.
        """
        if not isinstance(agent, PersonView) or not isinstance(system, SystemView):
            return False
        return any(
            isinstance(other, PersonView) and other.health == INFECTED and self._is_spreading(other, system)
            for other in agent.get_agents_here(agent.group)
        )

    @staticmethod
    def _get_person_recovery(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability `gamma` that an infectious person recovers in a step."""
        return system.get_parameter('gamma') if isinstance(agent, PersonView) else 0.0

    @staticmethod
    def _get_person_death(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability `mu / (1 - gamma)` that an infectious person dies.

        It is the probability of death of an infectious person who has not recovered in a step.

        The death follows the recovery in the step, so this conditional probability makes the death `mu` of the step.
        """
        gamma = system.get_parameter('gamma')
        if not isinstance(agent, PersonView) or gamma >= 1:
            return 0.0
        return system.get_parameter('mu') / (1 - gamma)

    @staticmethod
    def _get_person_waning(agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the probability `alpha` that a recovered person loses immunity in a step."""
        return system.get_parameter('alpha') if isinstance(agent, PersonView) else 0.0

    def _infect(self, person: HealthView, system: SystemViewProtocol) -> None:
        """Expose a susceptible person whom an infectious cellmate infects, or infect it without incubation."""
        if person.alive and float(person.health) == SUSCEPTIBLE and self._is_person_infected(person, system):
            person.health = EXPOSED if system.get_parameter('incubation') > 0 else INFECTED

    def _wane(self, person: HealthView, system: SystemViewProtocol) -> None:
        """Make a recovered person susceptible again with the probability `alpha`."""
        if (
            person.alive
            and float(person.health) == RECOVERED
            and system.random_state.random() < self._get_person_waning(person, system)
        ):
            person.health = SUSCEPTIBLE

    def _recover(self, person: HealthView, system: SystemViewProtocol) -> None:
        """Make an infectious person recover with the probability `gamma`."""
        if (
            person.alive
            and float(person.health) == INFECTED
            and system.random_state.random() < self._get_person_recovery(person, system)
        ):
            person.health = RECOVERED

    def _die(self, person: HealthView, system: SystemViewProtocol) -> None:
        """Make an infectious person who has not recovered die with the probability `mu / (1 - gamma)`."""
        if (
            person.alive
            and float(person.health) == INFECTED
            and system.random_state.random() < self._get_person_death(person, system)
        ):
            person.health = DEAD

    def _incubate(self, person: HealthView, system: SystemViewProtocol) -> None:
        """Make an exposed person infectious once it has been exposed for `incubation` steps."""
        if not person.alive:
            return
        held = count_held(person, system, 'incubation')
        if float(person.health) == EXPOSED and held + 1 >= system.get_parameter('incubation'):
            person.health = INFECTED

    def _get_person_transitions(self) -> list[Interaction]:
        """Return the transitions of the people of agent-based SIR.

        They are the infection, waning immunity, recovery, death, and incubation.
        """
        rules = [
            ('infection', self._infect, {'beta': self.beta, 'incubation': self.incubation}),
            ('waning', self._wane, {'alpha': self.alpha}),
            ('recovery', self._recover, {'gamma': self.gamma}),
            ('death', self._die, {'gamma': self.gamma, 'mu': self.mu}),
        ]
        if self.incubation > 0:
            rules.append(('incubation', self._incubate, {'incubation': self.incubation}))
        return [get_rule(label, 'people', rule, params) for label, rule, params in rules]

    def _build_system(self) -> System:
        """Return the system of people who walk on a grid and infect those in their cell."""
        rng = check_random_state(self.random_state)
        cells = rng.integers(0, list(self.shape), size=(self.people, 2))
        space = LatticeSpace(self.shape, boundary='fixed', metric='manhattan')
        group = PersonElement(
            'people',
            health=get_initial_health(self.people, self.infected, rng, INFECTED),
            values={'x': cells[:, 0], 'y': cells[:, 1]},
            n_members=self.people,
            space=space,
        )
        walk = MovementInteraction(
            'walk',
            target='people',
            condition=self._is_living_person,
            accept=self._get_person_step,
            params={
                'd': self.d,
                'lockdown_start': self.lockdown_start,
                'lockdown_length': self.lockdown_length,
                'lockdown_d': self.lockdown_d,
            },
        )
        return System(
            self.label,
            elements=[group],
            interactions=[walk, *self._get_person_transitions()],
            space=space,
        )


SYSTEM = 'agent_based_sir'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    AgentBasedSIRSystem(people=500, infected=5, beta=0.6, gamma=0.02, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(300.0))
)

# %%
# Compartments over time
# ----------------------
# Counting the health states of the people at every step, the infected should rise, peak, and decline while the
# recovered accumulate, and part of the population should never be infected.

health = np.array([trajectory.get_agents('people', frame).values['health'] for frame in range(len(trajectory.times))])
fig, ax = plt.subplots(figsize=(8, 4))
for value, label, color in [(0, 'susceptible', 'tab:blue'), (2, 'infected', 'tab:red'), (3, 'recovered', 'tab:green')]:
    ax.plot(trajectory.times, np.sum(health == value, axis=1), label=label, color=color)
ax.set_xlabel('step')
ax.set_ylabel('people')
ax.set_title(f'{np.sum(health[-1] == 0)} of 500 people never infected')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the final size grows with the infection probability, mortality
# kills, incubation delays, immunity wanes, and a lockdown stops the walks.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, random_state=None):
    """Return the trajectory of a system run until a time, seeded when it holds no seed of its own."""
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


def _health(trajectory, group, frame):
    """Return the health of the agents of a group at a frame."""
    return trajectory.get_agents(group, frame).values['health']


check_system(AgentBasedSIRSystem(people=500, infected=5, beta=0.6, gamma=0.02, random_state=0))
sizes = []
for beta in (0.05, 0.8):
    built = (
        AgentBasedSIRSystem(shape=(30, 30), people=300, infected=5, beta=beta, gamma=0.05, random_state=0)
        .prepare()
        .system_
    )
    sizes.append(np.sum(_health(_run_until(built, 200, random_state=0), 'people', 200) == 3))
assert sizes[1] > 2 * sizes[0]

extended = {'mu': 0.05, 'alpha': 0.05, 'incubation': 3}
built = (
    AgentBasedSIRSystem(shape=(20, 20), people=200, infected=10, beta=0.8, random_state=0, **extended).prepare().system_
)
extended_run = _run_until(built, 60, random_state=0)
health = np.concatenate([_health(extended_run, 'people', frame) for frame in range(0, 61, 3)])
assert {1.0, 2.0, 3.0, 4.0} <= set(np.unique(health).tolist())
locked = (
    AgentBasedSIRSystem(shape=(20, 20), people=200, lockdown_length=50, lockdown_d=0.0, random_state=0)
    .prepare()
    .system_
)
still = _run_until(locked, 5, random_state=0)
assert np.array_equal(still.get_agents('people', 5).locations, still.get_agents('people', 0).locations)
assert '\nReferences:\n' in str(AgentBasedSIRSystem.__doc__)
