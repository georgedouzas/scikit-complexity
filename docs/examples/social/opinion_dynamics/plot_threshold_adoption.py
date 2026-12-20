"""
# Threshold adoption

People scattered over a torus talk only to those within their social circle. An innovation starts with the few most
eager adopters and spreads either by infection, where one adopter in the circle is enough, or by influence, where the
share of adopters in the circle must exceed a personal threshold. Infection reaches everyone once the circles link up
into one network, a percolation transition in the size of the circles, while thresholds stall the spread early.
"""

# %%
# Three hundred people live on a torus of side 175 with circles of radius 9, below the percolation threshold, and the
# innovation spreads by infection from the 2.5 percent with the lowest thresholds. The blueprint shows the people
# after 30 steps on a grey background, adopters in yellow: whole linked groups have adopted while the people in
# groups without an innovator, in purple, never heard of it.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state

RULES = ('infection', 'influence')
THRESHOLDS = ('uniform', 'normal')
INNOVATORS = 0.025


@runtime_checkable
class AdopterView(AgentViewProtocol, Protocol):
    """View of an agent of the threshold adoption system, with whether it `adopted`."""

    adopted: float


class AdopterElement(Element):
    """Agent of the threshold adoption system, who adopts an innovation for good.

    The adoption holds the reach of the social circles and the threshold of every agent.

    Args:
        label:
            The label of the agent or group.

        adopted:
            Whether the agent starts as an adopter.

        values:
            Further values by name, such as the position `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The plane whose axes `x` and `y` place the members, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'adopted', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        adopted: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.adopted = adopted


class AdoptionInteraction(Interaction):
    """Synchronous adoption of the threshold system.

    Every agent adopts for good from its social circle. Under the rule `'infection'` an agent adopts once anyone in its
    social circle has adopted. Under the rule `'influence'` it adopts once the percentage of adopters in its circle
    exceeds its threshold, or in society when its circle is empty. Every agent decides from the adoptions at the start
    of the step.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of adopters.

        rule:
            `'infection'` or `'influence'`, the rule of adoption.

        reach:
            The distance within which other agents form an agent's social circle.

        threshold:
            The percentage of adopters in the social circle of every agent above which it adopts under the rule
            `'influence'`.

    Raises:
        ValidationError:
            The rule is unknown.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        rule: str = 'infection',
        reach: Annotated[float, RealSet.open(0, oo)] = 15.0,
        threshold: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 50.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.rule = rule
        self.reach = reach
        self.threshold = threshold

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The rule is unknown.
        """
        super()._check()
        if self.rule not in RULES:
            error_msg = f'Unknown adoption rule {self.rule!r} of {self.label}. Use one of {", ".join(RULES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the adoptions of every step as the rule of the system.

        Args:
            context:
                The namespace of the adopters.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._adopt)]

    def _adopt(self, system: SystemViewProtocol) -> None:
        """Let every agent that has not adopted adopt, from the adoptions at the start of the step.

        Args:
            system:
                The system view of the adoptions.
        """
        agents = [agent for agent in system.get_agents('target') if isinstance(agent, AdopterView)]
        adopting = [agent for agent in agents if float(agent.adopted) == 0.0 and self._adopts(agent, system)]
        for agent in adopting:
            agent.adopted = 1.0

    def _adopts(self, agent: AdopterView, system: SystemViewProtocol) -> bool:
        """Return whether an agent adopts from the adopters in its social circle, at its threshold.

        Without a circle, the adopters are those in society.
        """
        circle = [item for item in agent.get_neighbors(system.get_parameter('reach')) if isinstance(item, AdopterView)]
        adopters = sum(item.adopted for item in circle)
        if self.rule == 'infection':
            return adopters > 0
        if circle:
            return 100 * adopters / len(circle) > system.get_parameter('threshold', agent)
        society = [item for item in system.get_agents('target') if isinstance(item, AdopterView)]
        return 100 * sum(item.adopted for item in society) / len(society) > system.get_parameter('threshold', agent)


class ThresholdAdoptionSystem(BaseSystem):
    """The threshold adoption system in social circles.

    It is started by the 2.5% of agents with the lowest thresholds. The system has the group `people`.

    Args:
        n_agents:
            The number of agents, placed at random on a square torus.

        size:
            The side of the torus.

        reach:
            The distance within which other agents form an agent's social circle.

        rule:
            `'infection'` to adopt after one adopter in the circle, or `'influence'` to adopt above a threshold.

        thresholds:
            `'uniform'` for thresholds uniform on 1 to 100 percent, or `'normal'` for a normal distribution of mean 50
            and standard deviation 50 clipped to 1 to 100.

        shifting:
            The share of agents that move one unit in a random direction every step.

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
        - Granovetter 1978
        - Hamill and Gilbert 2016
    """

    _topics = ('opinion', 'agents', 'innovation', 'threshold')

    def __init__(
        self,
        *,
        n_agents: int = 300,
        size: float = 175.0,
        reach: float = 15.0,
        rule: str = 'infection',
        thresholds: str = 'uniform',
        shifting: float = 0.0,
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
        self.n_agents = n_agents
        self.size = size
        self.reach = reach
        self.rule = rule
        self.thresholds = thresholds
        self.shifting = shifting

    @staticmethod
    def _shift(agent: AgentViewProtocol, system: SystemViewProtocol, size: float) -> Array:
        """Return the position one unit away from an agent in a random direction.

        It is wrapped on a square torus.
        """
        angle = system.random_state.uniform(0, 2 * np.pi)
        position = np.asarray(agent.location, dtype=float) + np.array([np.cos(angle), np.sin(angle)])
        return np.mod(position, size)

    def _check(self) -> None:
        """Raise an error for an unknown distribution of the thresholds.

        Raises:
            ValidationError:
                The thresholds are neither `'uniform'` nor `'normal'`.
        """
        super()._check()
        if self.thresholds not in THRESHOLDS:
            error_msg = (
                f'{type(self).__name__} has no thresholds {self.thresholds!r}. Use one of {", ".join(THRESHOLDS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        drawn = (
            rng.uniform(1, 100, self.n_agents)
            if self.thresholds == 'uniform'
            else np.clip(rng.normal(50, 50, self.n_agents), 1, 100)
        )
        innovators = np.argsort(drawn)[: max(1, round(INNOVATORS * self.n_agents))]
        adopted = np.zeros(self.n_agents)
        adopted[innovators] = 1.0
        space = ContinuousSpace(extent=(self.size, self.size), boundary='periodic')
        x, y = rng.uniform(0, self.size, (self.n_agents, 2)).T
        people = AdopterElement(
            'people',
            adopted=adopted,
            values={'x': x, 'y': y},
            n_members=self.n_agents,
            space=space,
        )
        return System(
            self.label,
            elements=[people],
            interactions=[
                MovementInteraction(
                    'shift',
                    target='people',
                    step=lambda agent, system: self._shift(agent, system, self.size),
                    probability=self.shifting,
                ),
                AdoptionInteraction('adoption', target='people', rule=self.rule, reach=self.reach, threshold=drawn),
            ],
            space=space,
        )


SYSTEM = 'threshold_adoption'
N_AGENTS, SIZE, STEPS = 300, 175.0, 30

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(origin='/people', name='people', background=[110, 110, 110]),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = ThresholdAdoptionSystem(reach=9.0, random_state=0).prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Percolation of the social circles
# ---------------------------------
# A circle of radius `r` holds on average `k = N pi r^2 / L^2` others. Random disks link into a spanning network at the
# critical mean degree `k_c ~ 4.51` of continuum percolation, so by infection the final share of adopters should jump
# from the few innovators to everyone around `k_c`. By influence, adopters must outnumber a threshold share of each
# circle, and the spread should stall at a small share for every circle size.

reaches = np.linspace(4.0, 30.0, 14)
degrees = N_AGENTS * np.pi * reaches**2 / SIZE**2
fig, (series, sweep) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(
    trajectory.times,
    [trajectory.get_agents('people', frame).values['adopted'].mean() for frame in range(STEPS + 1)],
)
series.set_xlabel('step')
series.set_ylabel('share of adopters')
series.set_title('Infection with circles of radius 9')
for rule, color in (('infection', 'C0'), ('influence', 'C1')):
    finals = []
    for reach in reaches:
        finals.append(
            np.mean(
                [
                    ThresholdAdoptionSystem(reach=reach, rule=rule, random_state=seed)
                    .prepare()
                    .simulate(horizon=STEPS)
                    .get_agents('people', STEPS)
                    .values['adopted']
                    .mean()
                    for seed in range(3)
                ],
            ),
        )
    sweep.plot(degrees, finals, 'o-', color=color, label=rule)
sweep.axvline(4.51, color='grey', linestyle='--', label='k_c ~ 4.51')
sweep.set_xscale('log')
sweep.set_xlabel('mean number of others in a circle k')
sweep.set_ylabel('final share of adopters')
sweep.set_title('Infection percolates, influence stalls')
sweep.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and adoption by infection reaches everyone and never
# decreases.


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


check_system(ThresholdAdoptionSystem(reach=9.0, random_state=0))

# Adoption by infection with a reach of 15 reaches everyone and never decreases.
trajectory = _run(ThresholdAdoptionSystem(random_state=0), 25)
shares = [_values(trajectory, 'people', 'adopted', frame).mean() for frame in range(26)]
assert shares[-1] == 1.0
assert np.all(np.diff(shares) >= 0)

# An unknown adoption rule raises a validation error when the system compiles.
with expect_error(ValidationError, 'Unknown adoption rule'):
    _run(ThresholdAdoptionSystem(n_agents=40, size=60.0, rule='contagion', random_state=0), 1)

# The adoption holds its reach, followed after `set_params`.
adoption = ThresholdAdoptionSystem(random_state=0).prepare().system_
assert adoption.get_params()['adoption__reach'] == 15.0
trajectory = _run(adoption.set_params(adoption__reach=1e-6, shift__probability=0.0), 5)
assert _values(trajectory, 'people', 'adopted').mean() == _values(trajectory, 'people', 'adopted', 0).mean()

# The adoption holds the thresholds of every agent.
adoption = ThresholdAdoptionSystem(n_agents=100, rule='influence', random_state=0).prepare().system_
assert np.shape(adoption.get_params()['adoption__threshold']) == (100,)
trajectory = _run(adoption.set_params(adoption__threshold=100.0), 5)
assert _values(trajectory, 'people', 'adopted').mean() == _values(trajectory, 'people', 'adopted', 0).mean()
