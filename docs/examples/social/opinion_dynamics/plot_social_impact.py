"""
# Social impact theory

Every person feels the persuasion of those who disagree and the support of those who agree, weakened with distance, and
changes opinion when the net pressure to change is positive. The majority grows, but a minority can survive in compact
clusters, where its members support each other, and the grid freezes into a static pattern.
"""

# %%
# The example builds `SocialImpactSystem` on a 15 by 15 grid with half of the people of each opinion, random
# persuasiveness and supportiveness, the distance exponent 2, and no noise, and runs for 20 steps. The default
# blueprint shows the grid, coloured by opinion.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.social.opinion_dynamics import get_shares
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, PerMember, Role, check_random_state


@runtime_checkable
class InfluenceeView(AgentViewProtocol, Protocol):
    """View of an agent of the social impact system, with its `opinion`."""

    opinion: float


class InfluenceeElement(Element):
    """Agent of the social impact system.

    It holds an opinion of -1 or 1. The impact holds the persuasiveness and the supportiveness of every agent, the decay
    of the distance, and the noise.

    Args:
        label:
            The label of the agent or group.

        opinion:
            The initial opinion, -1 or 1.

        x:
            The column of the cell of the agent on a lattice, one per agent or shared.

        y:
            The row of the cell of the agent on a lattice, one per agent or shared.

        n_members:
            The number of agents, or `None` for one.

        space:
            The lattice the agents live on, whose axes `x` and `y` make `x` and `y` their cell, or `None`.
    """

    _visual = ('agents', {'color_by': 'opinion', 'color_range': (-1.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        opinion: Annotated[object, ZZ] = 1.0,
        x: object = 0,
        y: object = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.opinion = opinion
        self.x = x
        self.y = y


class SocialImpactInteraction(Interaction):
    """Synchronous update of the social impact system.

    Every agent takes the opinion of the stronger impact. The impact on agent `i` is
    `I_i = sum_j t_j (1 - o_i o_j) / d_ij^a - sum_j s_j (1 + o_i o_j) / d_ij^a`, with the persuasiveness `t`, the
    supportiveness `s`, and the distance `d` on the grid, where an agent supports itself from distance 1. The impact is
    the net pressure to change, whatever the opinion, so an agent flips its opinion when `I_i + h_i > 0`, with a uniform
    random field `h_i`. Every agent decides from the opinions at the start of the step.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents.

        exponent:
            The exponent `a` of the distance by which impact decays.

        noise:
            The half-width of the uniform random field `h_i` added to the impact on every agent and step.

        persuasiveness:
            The strength `t_i` with which every agent persuades agents of the other opinion.

        supportiveness:
            The strength `s_i` with which every agent supports agents of its opinion.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        exponent: Annotated[float, RealSet.open(0, oo)] = 2.0,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        persuasiveness: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        supportiveness: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.exponent = exponent
        self.noise = noise
        self.persuasiveness = persuasiveness
        self.supportiveness = supportiveness

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of every opinion, from the opinions at the start of the step, as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._update)]

    def _update(self, system: SystemView) -> None:
        """Set the opinion of every agent from the opinions at the start of the step."""
        agents = cast(list[InfluenceeView], system.get_agents('target'))
        strengths = np.array(
            [[system.get_parameter(name, agent) for name in ('persuasiveness', 'supportiveness')] for agent in agents],
        )
        opinions = [float(self._get_opinion(agent, agents, strengths, system)) for agent in agents]
        for agent, opinion in zip(agents, opinions, strict=True):
            agent.opinion = opinion

    def _get_impact(
        self,
        agent: InfluenceeView,
        agents: list[InfluenceeView],
        strengths: Array,
        system: SystemViewProtocol,
    ) -> float:
        """Return the net pressure to change on an agent from every agent of the group.

        The agent itself counts from distance 1, and the strengths hold the persuasiveness and the supportiveness of
        every agent in a row.
        """
        locations = np.array([item.location for item in agents], dtype=float)
        distances = np.linalg.norm(locations - np.asarray(agent.location, dtype=float), axis=-1)
        distances[[item.id == agent.id for item in agents]] = 1.0
        weights = distances ** -system.get_parameter('exponent')
        agreement = agent.opinion * np.array([item.opinion for item in agents], dtype=float)
        persuasion, support = strengths[:, 0], strengths[:, 1]
        return float((weights * persuasion * (1 - agreement)).sum() - (weights * support * (1 + agreement)).sum())

    def _get_opinion(
        self,
        agent: InfluenceeView,
        agents: list[InfluenceeView],
        strengths: Array,
        system: SystemViewProtocol,
    ) -> float:
        """Return the opposite opinion of an agent under a positive net pressure to change.

        Otherwise it is its own.
        """
        noise = system.get_parameter('noise')
        field = system.random_state.uniform(-noise, noise)
        return (
            -agent.opinion if self._get_impact(agent, agents, strengths, system) + field > 0 else float(agent.opinion)
        )


class SocialImpactSystem(BaseSystem):
    """The social impact system on a full grid.

    The persuasiveness and the supportiveness are random. The system has the group `people`.

    Args:
        shape:
            The number of columns and rows of the grid.

        share:
            The share of agents with opinion 1, the others holding -1.

        exponent:
            The exponent of the distance by which impact decays.

        noise:
            The half-width of the uniform random field.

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
        - Nowak, Szamrej, and Latané 1990
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('opinion', 'agents', 'grid', 'clusters')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (15, 15),
        share: float = 0.5,
        exponent: float = 2.0,
        noise: float = 0.0,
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
        self.share = share
        self.exponent = exponent
        self.noise = noise

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        size = self.shape[0] * self.shape[1]
        people = InfluenceeElement(
            'people',
            opinion=2 * get_shares(size, self.share, rng) - 1,
            x=np.arange(size) // self.shape[1],
            y=np.arange(size) % self.shape[1],
            n_members=size,
            space=LatticeSpace((self.shape[0], self.shape[1]), boundary='fixed', capacity=1),
        )
        return System(
            self.label,
            elements=[people],
            interactions=[
                SocialImpactInteraction(
                    'impact',
                    target='people',
                    exponent=self.exponent,
                    noise=self.noise,
                    persuasiveness=rng.random(size),
                    supportiveness=rng.random(size),
                ),
            ],
        )


SYSTEM = 'social_impact'

system = SocialImpactSystem(random_state=2)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.set_params(random_state=0).prepare().simulate(horizon=20, observers=[observer])

# %%
# Consensus or a surviving minority
# ---------------------------------
# Without noise the dynamics should stop changing within a few steps. Depending on the start, the minority either
# vanishes, a consensus, or survives as clusters that hold a stable share, and a steeper decay of impact with distance
# should protect the clusters more often.

fig, ax = plt.subplots(figsize=(7, 4.5))
for exponent, style in [(2.0, '-'), (3.0, '--')]:
    for seed in range(6):
        run = SocialImpactSystem(exponent=exponent, random_state=seed).prepare().simulate(horizon=20)
        trajectory = run
        shares = [
            np.mean(np.asarray(trajectory.get_agents('people', frame).values['opinion']) > 0)
            for frame in range(len(trajectory.times))
        ]
        ax.plot(
            trajectory.times,
            shares,
            style,
            color=f'C{seed}',
            label=f'exponent {exponent:g}' if seed == 0 else None,
        )
ax.set_xlabel('step')
ax.set_ylabel('share of opinion +1')
ax.set_title('Six starts for each exponent of the decay of impact')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a static pattern with surviving minority clusters forms,
# and pressure alone flips agents.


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


check_system(SocialImpactSystem(random_state=2))

# Social impact settles into a static pattern where clusters of the minority survive.
trajectory = _run(SocialImpactSystem(random_state=2), 10)
last, previous = _values(trajectory, 'people', 'opinion'), _values(trajectory, 'people', 'opinion', 9)
assert np.array_equal(last, previous)
assert 0 < (last > 0).mean() < 1

# Agents who all share one opinion feel no pressure to change and keep it without noise.
trajectory = _run(SocialImpactSystem(shape=(6, 6), share=0.0, random_state=0), 5)
assert all((_values(trajectory, 'people', 'opinion', frame) == -1).all() for frame in range(6))

# A lone dissenter surrounded by the other opinion flips to it.
system = SocialImpactSystem(shape=(5, 5), share=0.0, random_state=0).prepare().system_
opinions = np.full(25, -1.0)
opinions[12] = 1.0
system.elements[0].set_params(opinion=opinions)
trajectory = _run(system, 1)
assert (_values(trajectory, 'people', 'opinion', 1) == -1).all()

# The impact holds the noise, and a large noise set on it moves agents without pressure.
system = SocialImpactSystem(shape=(6, 6), share=0.0, random_state=0).prepare().system_
assert system.get_params()['impact__noise'] == 0.0
trajectory = _run(system.set_params(impact__noise=1e6), 1)
assert (_values(trajectory, 'people', 'opinion', 1) == 1).any()

# A lone dissenter whom nobody persuades keeps its opinion after the strengths are set on the impact.
system = SocialImpactSystem(shape=(5, 5), share=0.0, random_state=0).prepare().system_
assert np.shape(system.get_params()['impact__persuasiveness']) == (25,)
opinions = np.full(25, -1.0)
opinions[12] = 1.0
system.elements[0].set_params(opinion=opinions)
trajectory = _run(system.set_params(impact__persuasiveness=0.0, impact__supportiveness=1.0), 1)
assert _values(trajectory, 'people', 'opinion', 1)[12] == 1
