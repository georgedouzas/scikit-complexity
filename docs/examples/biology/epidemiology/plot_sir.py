"""
# SIR

A single outbreak: the infected grow, peak when the susceptibles fall below the threshold gamma / beta, and die out,
leaving part of the population never infected. Every infection and recovery is a random event of one individual, so
the curves are jagged.
"""

# %%
# The system runs as a jump process. The blueprint shows the three compartments in one time series view over the
# whole run, in the usual colours.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN
from scipy.optimize import brentq

from shared.biology.epidemiology_factories import InfectionInteraction, RecoveryInteraction
from shared.biology.kinetics import CompartmentElement
from shared.checks import check_system
from shared.general.agents import MovementInteraction
from shared.general.elements import NonnegativeElement
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace, NetworkSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.enums import FormKind
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, check_random_state

SUSCEPTIBLE, INFECTED, RECOVERED = 0.0, 2.0, 3.0


SIR_MODES = ('rate', 'jump', 'langevin', 'agents')


AGENTS = {'graph': None, 'n_nodes': 20, 'residents': 20, 'tau': 0.05, 'days': 14.0, 'm': 0.05}


@runtime_checkable
class TravellerView(AgentViewProtocol, Protocol):
    """View of a traveller, with its health as an attribute.

    The rules of `SIRSystem` read it with a checked type.
    """

    health: float


class TravellerElement(Element):
    """Residents of the cities at the nodes of a network.

    The residents infect fellow residents and travel to neighbouring cities.

    In its own activation, an infected traveller infects the susceptible travellers of its node, and it recovers after
    a residence of a number of steps. A `MovementInteraction` moves it to a random neighbouring node. Health is 0
    susceptible, 2 infected, or 3 recovered.

    Args:
        label:
            The label of the agent or group.

        health:
            The health state.

        values:
            Further values by name, such as the node `node` of the members.

        n_members:
            The number of members, or `None` for one.

        space:
            The network the members live on, or `None`.
    """

    _visual = ('agents', {'color_by': 'health', 'color_range': (0.0, 3.0)})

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


class SIRSystem(BaseSystem):
    """An epidemic that moves individuals from susceptible to infected to recovered.

    In the modes of the reactions the population is well mixed in the compartments `S`, `I`, and `R`, as rate
    equations in the mode `'rate'`, random events of single individuals in the mode `'jump'`, or chemical Langevin
    equations in the mode `'langevin'`.

    In the mode `'agents'` the individuals are travellers in cities at the nodes of a network, and the system has the
    group `travellers`. Every node starts with the same number of susceptible residents, and one resident of a random
    node is infected. In its own activation an infected traveller infects every susceptible traveller of its node with
    the probability `tau`, it recovers after `days` steps, and it moves to a random neighbouring node with the
    probability `m`. The settings of the travellers are `mode_params`, whose keys and defaults are `AGENTS`: the
    NetworkX `graph` of the cities, or `None` for a Barabási-Albert graph of `n_nodes` nodes drawn from the random
    state, and `residents`, `tau`, `days`, and `m`.

    Args:
        susceptible:
            The initial number of susceptible individuals of the compartments.

        infected:
            The initial number of infected individuals of the compartments.

        recovered:
            The initial number of recovered individuals of the compartments.

        beta:
            The infection rate per susceptible-infected pair of the compartments.

        gamma:
            The recovery rate of the compartments.

        mode:
            The form of the epidemic, `'rate'`, `'jump'`, or `'langevin'` for the reactions of the compartments, or
            `'agents'` for travellers on a network.

        mode_params:
            The settings of the travellers by name, or `None` for the defaults of `AGENTS`. Only the mode `'agents'`
            takes them.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Kermack and McKendrick 1927
        - Datseris and Parlitz 2022
        - Thurner et al. 2018
    """

    _topics = ('compartments', 'ode', 'jump', 'agents', 'network', 'transport')

    def __init__(
        self,
        *,
        susceptible: float = 990.0,
        infected: float = 10.0,
        recovered: float = 0.0,
        beta: float = 0.0003,
        gamma: float = 0.1,
        mode: str = 'rate',
        mode_params: Mapping[str, object] | None = None,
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
        self.susceptible = susceptible
        self.infected = infected
        self.recovered = recovered
        self.beta = beta
        self.gamma = gamma
        self.mode = mode
        self.mode_params = mode_params

    def _check(self) -> None:
        """Raise an error for an unknown mode, or settings of the travellers that do not fit the mode.

        Raises:
            ValidationError:
                The mode is unknown, `mode_params` is given to a mode of the compartments, or it names an unknown
                setting.
        """
        super()._check()
        if self.mode not in SIR_MODES:
            error_msg = f'The mode of SIRSystem {self.label!r} is {self.mode!r}. Use one of {", ".join(SIR_MODES)}.'
            raise ValidationError(error_msg)
        if self.mode_params is None:
            return
        if self.mode != 'agents':
            error_msg = (
                f"SIRSystem {self.label!r} has mode_params for the mode {self.mode!r}. Only the mode 'agents' takes "
                'them.'
            )
            raise ValidationError(error_msg)
        unknown = sorted(set(self.mode_params) - set(AGENTS))
        if unknown:
            error_msg = (
                f'The mode_params of SIRSystem {self.label!r} name the unknown setting {unknown[0]!r}. Use one of '
                f'{", ".join(AGENTS)}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_step(agent: AgentViewProtocol, destination: object, system: SystemViewProtocol) -> float:
        """Return the probability `m` of the travel that a traveller moves to a neighbouring node."""
        return float(cast(float, system.get_constant('m'))) if isinstance(agent, TravellerView) else 0.0

    @staticmethod
    def _infect(traveller: TravellerView, system: SystemViewProtocol) -> None:
        """Let an infected traveller infect every susceptible traveller of its node, with the probability `tau`."""
        if not traveller.alive or float(traveller.health) != INFECTED:
            return
        tau = float(cast(float, system.get_constant('tau')))
        infected = [
            other
            for other in cast(list[TravellerView], traveller.get_agents_here(traveller.group))
            if other is not traveller
            and float(other.health) == SUSCEPTIBLE
            and bool(system.random_state.random() < tau)
        ]
        for other in infected:
            other.health = INFECTED

    @staticmethod
    def _recover(traveller: TravellerView, system: SystemViewProtocol) -> None:
        """Make an infected traveller recover after `days` whole steps of infection."""
        if not traveller.alive:
            return
        value = float(traveller.health)
        record = system.storage.get(f'recovery.{traveller.id}')
        held = record[1] + 1 if isinstance(record, tuple) and record[0] == value else 0
        system.storage[f'recovery.{traveller.id}'] = (value, held)
        days = float(cast(float, system.get_constant('days')))
        if value == INFECTED and held + 1 >= math.floor(days) + 1:
            traveller.health = RECOVERED

    def _get_travellers(self, settings: Mapping[str, object]) -> System:
        """Return the system of the travellers in the cities at the nodes of a network.

        The rules read `tau`, `days`, and `m` as constants of the infection, the recovery, and the travel.
        """
        rng = check_random_state(self.random_state)
        graph = settings['graph']
        if graph is None:
            graph = nx.barabasi_albert_graph(int(cast(int, settings['n_nodes'])), 2, seed=rng)
        nodes = list(nx.nodes(graph))
        residents = int(cast(int, settings['residents']))
        size = residents * len(nodes)
        health = np.zeros(size)
        health[rng.choice(size, size=1, replace=False)] = INFECTED
        space = NetworkSpace(graph)
        group = TravellerElement(
            'travellers',
            health=health,
            values={'node': np.array([node for node in nodes for _ in range(residents)])},
            n_members=size,
            space=space,
        )
        infection = Interaction(
            'infection',
            roles={'target': 'travellers'},
            constants={'tau': settings['tau']},
            laws=lambda s: [DynamicLaw(target=s.target, update=self._infect)],
        )
        recovery = Interaction(
            'recovery',
            roles={'target': 'travellers'},
            constants={'days': settings['days']},
            laws=lambda s: [DynamicLaw(target=s.target, update=self._recover)],
        )
        travel = MovementInteraction(
            'travel',
            target='travellers',
            accept=self._get_step,
            constants={'m': settings['m']},
        )
        return System(self.label, elements=[group], interactions=[infection, recovery, travel], space=space)

    def _build_system(self) -> System:
        """Return the system of the compartments, or of the travellers in the mode `'agents'`."""
        if self.mode == 'agents':
            return self._get_travellers(AGENTS | dict(self.mode_params or {}))
        species = {'S': self.susceptible, 'I': self.infected, 'R': self.recovered}
        interactions = [
            InfectionInteraction('infection', susceptible='S', infected='I', beta=self.beta, mode=self.mode),
            RecoveryInteraction('recovery', infected='I', recovered='R', gamma=self.gamma, mode=self.mode),
        ]
        return System(
            self.label,
            elements=[NonnegativeElement(name, x=amount) for name, amount in species.items()],
            interactions=interactions,
        )


SYSTEM = 'sir'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
colors = {'S': [70, 130, 230], 'I': [230, 60, 60], 'R': [80, 190, 90]}
compartments = rrb.TimeSeriesView(
    origin='/',
    contents=[f'/{name}/**' for name in colors],
    name='S, I, R',
    defaults=[rr.SeriesLines.from_fields(widths=2.5)],
    axis_x=rrb.TimeAxis(view_range=whole_run),
    overrides={f'{name}/x': rr.SeriesLines.from_fields(colors=color).visualizer() for name, color in colors.items()},
)
blueprint = rrb.Blueprint(
    compartments,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = SIRSystem(mode='jump', random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(161.0))

# %%
# Final size of the epidemic
# --------------------------
# For `dS/dt = -beta S I` and `dI/dt = beta S I - gamma I`, the susceptibles left at the end solve the final-size
# equation `S = S0 exp(-(beta / gamma) (N - S))`, with `N` the population. The simulated susceptibles should settle
# close to its solution, up to the randomness of a single outbreak.

susceptible, infected = trajectory.get_values('S.x'), trajectory.get_values('I.x')
total = susceptible[0] + infected[0] + trajectory.get_values('R.x')[0]
ratio = 0.0003 / 0.1
final = brentq(lambda s: s - susceptible[0] * np.exp(-ratio * (total - s)), 1e-9, susceptible[0] - 1e-9)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(trajectory.times, susceptible, label='susceptible', color='tab:blue')
ax.plot(trajectory.times, infected, label='infected', color='tab:red')
ax.axhline(final, color='black', linestyle='--', label=f'final-size equation: {final:.0f}')
ax.set_xlabel('time')
ax.set_ylabel('individuals')
ax.set_title(f'Susceptibles left: {susceptible[-1]:.0f} simulated, {final:.0f} predicted')
ax.legend()
plt.show()

# %%
# Travellers on a network
# -----------------------
# In the mode `'agents'` the individuals are travellers who live in cities at the nodes of a network and move along its
# edges. One infected traveller starts an epidemic that spreads within cities and is carried between them. Counting
# the health states of the travellers, the infected should rise, peak, and decline while the recovered accumulate, as
# in the well-mixed epidemic but slowed by the travel between cities.

travellers = (
    SIRSystem(mode='agents', mode_params={'residents': 20}, random_state=0).prepare().simulate(horizon=np.arange(151.0))
)
health = np.array(
    [travellers.get_agents('travellers', frame).values['health'] for frame in range(len(travellers.times))],
)
fig, ax = plt.subplots(figsize=(8, 4))
for value, label in [(0, 'susceptible'), (2, 'infected'), (3, 'recovered')]:
    ax.plot(travellers.times, np.sum(health == value, axis=1), label=label)
ax.set_xlabel('step')
ax.set_ylabel('travellers')
ax.set_title(f'{np.sum(health[-1] == 0)} of {health.shape[1]} travellers never infected')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, random infection and recovery make a jump process of whole
# counts, the deterministic ones keep the population, and travellers carry the infection between cities.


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


check_system(SIRSystem(mode='jump', random_state=0))
jumps = System(
    elements=[CompartmentElement('S', x=990), CompartmentElement('I', x=10), CompartmentElement('R')],
    interactions=[
        InfectionInteraction('infection', susceptible='S', infected='I', beta=0.0005, mode='jump'),
        RecoveryInteraction('recovery', infected='I', recovered='R', gamma=0.1, mode='jump'),
    ],
    random_state=3,
)
assert PassCompiler().prepare(jumps).apply().problem_.form == FormKind.JUMP
states = jumps.prepare().simulate(horizon=np.arange(51.0)).states
assert np.all(states >= 0)
assert np.all(states == np.round(states))
assert np.allclose(states.sum(axis=1), 1000)

rates = System(
    elements=[CompartmentElement('S', x=990), CompartmentElement('I', x=10), CompartmentElement('R')],
    interactions=[
        InfectionInteraction('infection', susceptible='S', infected='I', beta=0.0005),
        RecoveryInteraction('recovery', infected='I', recovered='R', gamma=0.1),
    ],
)
states = rates.prepare().simulate(horizon=np.arange(51.0)).states
assert np.allclose(states.sum(axis=1), 1000)

run = _run_until(SIRSystem(mode='agents', mode_params={'tau': 0.1, 'm': 0.1}, random_state=0), 150, random_state=0)
final = run.get_agents('travellers', 150)
recovered = final.values['health'] == 3
assert recovered.sum() > 50
assert len({final.locations[index] for index in np.flatnonzero(recovered)}) > 5
