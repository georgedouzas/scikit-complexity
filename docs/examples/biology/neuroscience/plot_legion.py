"""
# LEGION

A lattice of relaxation oscillators segments a stimulus into its objects. Oscillators of one connected object excite
each other and fire together, and a global inhibitor lets only one object be active at a time, so the two objects of
the stimulus take turns, each one a synchronized block.
"""

# %%
# The example builds `LegionSystem` with its default stimulus of two objects on a 4 by 4 lattice, an L-shape at the
# top left and a bar at the right, and the faster slow time scale `epsilon = 0.1`, so that several turns fit in the
# run. The observer saves every step with the default blueprint, whose primary view shows the oscillators.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, oo, tanh
from sage.sets.real_set import RealSet
from scipy.ndimage import convolve

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    laplacian,
    logistic,
    reduction,
)
from skcomplex.components.spaces import BaseSpace, CellSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, PerMember, Role, check_random_state

SILENT = -2.0


NEAREST = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])


LEGION_OBJECTS = ((1, 1, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 1))


class InhibitorElement(Element):
    """Global inhibitor of a LEGION network, with its activity `z`.

    Args:
        label:
            The label of the inhibitor.

        z:
            The initial activity.
    """

    def __init__(
        self,
        label: str,
        *,
        z: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.z = z


class InhibitorDecayInteraction(Interaction):
    """Decay of a global inhibitor without drive, `z' = -phi z`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the inhibitor, whose value is `z`.

        phi:
            The rate of the inhibitor.
    """

    def __init__(self, label: str, *, target: Role, phi: Annotated[float, RealSet.open(0, oo)] = 3.0) -> None:
        super().__init__(label)
        self.target = target
        self.phi = phi

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the decay of the inhibitor.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.z'),
                rate=-context.get_value('phi') * context.get_value(f'{self.target}.z'),
            ),
        ]


class TermanWangElement(Element):
    """Relaxation oscillators of Terman and Wang, one per site of a LEGION lattice.

    The marks `m` and the shares `share` are the stimulus of a lattice of oscillators, the data its coupling reads.
    The coupling along the bonds adds `W share m (sum_k m_k H(x_k - theta_x))` over the four nearest sites, where `H`
    is a smooth step of width `kappa`, `m` marks the stimulated sites, so only stimulated neighbours excite each other,
    and `share` divides the total weight `W` of the coupling among the stimulated neighbours of the site.

    Args:
        label:
            The label of the oscillator or the lattice field.

        x:
            The initial fast variable.

        y:
            The initial slow variable.

        m:
            1 for a stimulated site and 0 otherwise.

        share:
            The share of the total excitatory weight that each stimulated neighbour carries into the site.

        space:
            The lattice whose sites hold one oscillator each, or `None` for one oscillator.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float | Array = SILENT,
        y: float | Array = 0.0,
        m: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        share: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x
        self.y = y
        self.m = m
        self.share = share


class TermanWangInteraction(Interaction):
    """Dynamics of relaxation oscillators of Terman and Wang.

    The fast variable follows `x' = 3x - x³ + 2 - y + I` and the slow one `y' = epsilon (gamma (1 + tanh(x / beta)) -
    y)`. A positive input `I` makes the oscillator oscillate and a negative one makes it excitable.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillators, whose values are `x` and `y`.

        I:
            The external input of every oscillator.

        epsilon:
            The time scale of the slow variable.

        gamma:
            The height of the slow nullcline.

        beta:
            The width of the slow nullcline's step.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        I: Annotated[npt.ArrayLike, PerMember('target')] = 0.2,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 0.02,
        gamma: Annotated[float, RealSet.open(0, oo)] = 6.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.I = I
        self.epsilon = epsilon
        self.gamma = gamma
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fast variable and the slow recovery of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context.get_value(self.target)
        self.laws_ = [
            DynamicLaw(target=s.x, rate=3 * s.x - s.x**3 + 2 - s.y + context.get_value('I')),
            DynamicLaw(
                target=s.y,
                rate=context.get_value('epsilon')
                * (context.get_value('gamma') * (1 + tanh(s.x / context.get_value('beta'))) - s.y),
            ),
        ]


class GlobalInhibitionInteraction(Interaction):
    """Inhibition of every oscillator of a lattice by a global inhibitor.

    The inhibition acts once the inhibitor exceeds its threshold.

    Every oscillator gets `-W_z H(z - theta_z)` from the inhibitor, a smooth step of width `kappa` of the oscillator.
    It is the coupling of the members of a group to a hub element, and `InhibitorDriveInteraction` drives the hub.

    Args:
        label:
            The label of the interaction.

        oscillators:
            The path of the lattice of oscillators.

        inhibitor:
            The path of the inhibitor.

        W_z:
            The strength of the inhibition.

        theta_z:
            The threshold of the inhibitor.

        kappa:
            The width of the smooth steps.
    """

    def __init__(
        self,
        label: str,
        *,
        oscillators: Role,
        inhibitor: Role,
        W_z: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        theta_z: float = 0.1,
        kappa: Annotated[float, RealSet.open(0, oo)] = 0.02,
    ) -> None:
        super().__init__(label)
        self.oscillators = oscillators
        self.inhibitor = inhibitor
        self.W_z = W_z
        self.theta_z = theta_z
        self.kappa = kappa

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the inhibition `-W_z H(z - theta_z)` of every oscillator.

        Args:
            context:
                The namespace of the oscillators and the inhibitor.
        """
        super()._prepare(context)
        member, hub = context.get_value(self.oscillators), context.get_value(self.inhibitor)
        inhibition = -context.get_value('W_z') * logistic(
            hub.z - context.get_value('theta_z'),
            0,
            context.get_value('kappa'),
        )
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=member.x, rate=inhibition)]


class InhibitorDriveInteraction(Interaction):
    """Drive of a global inhibitor by the largest activity of the lattice oscillators.

    The activity is `m H(x - theta_x)`.

    The inhibitor gets `phi max_j m_j H(x_j - theta_x)`, with the rate `phi` of the inhibitor and a smooth step of
    width `kappa` of every oscillator, so it is driven when at least one stimulated oscillator is active. It is the
    coupling of a hub element to a group by the largest value over the group.

    Args:
        label:
            The label of the interaction.

        inhibitor:
            The path of the inhibitor.

        oscillators:
            The path of the lattice of oscillators.

        phi:
            The rate of the inhibitor.

        theta_x:
            The threshold of the active phase.

        kappa:
            The width of the smooth steps.
    """

    def __init__(
        self,
        label: str,
        *,
        inhibitor: Role,
        oscillators: Role,
        phi: Annotated[float, RealSet.open(0, oo)] = 3.0,
        theta_x: float = -0.5,
        kappa: Annotated[float, RealSet.open(0, oo)] = 0.02,
    ) -> None:
        super().__init__(label)
        self.inhibitor = inhibitor
        self.oscillators = oscillators
        self.phi = phi
        self.theta_x = theta_x
        self.kappa = kappa

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drive `phi max_j m_j H(x_j - theta_x)` of the inhibitor.

        Args:
            context:
                The namespace of the inhibitor and the oscillators.
        """
        super()._prepare(context)
        hub, other = context.get_value(self.inhibitor), context.get_value(self.oscillators)
        drive = (
            context.get_value('phi')
            * other.m
            * logistic(other.x - context.get_value('theta_x'), 0, context.get_value('kappa'))
            * SR(1)
        )
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=hub.z, rate=reduction(drive, kind='max', over=other))]


class LegionSystem(BaseSystem):
    """A LEGION network, a lattice of relaxation oscillators.

    The network segments a stimulus into its objects.

    Stimulated oscillators excite their stimulated neighbours, so each connected object synchronizes, and a global
    inhibitor lets only one object be active at a time, so different objects take turns. The inhibitor is driven by the
    largest activity of the oscillators, so one active oscillator drives it fully. Unstimulated sites have a negative
    input and stay silent.

    The default `epsilon = 0.1` gives a cycle of about 60 time units, so with the default stimulus the second object
    first fires near `t = 51` and the first near `t = 70`. The value 0.02 of Terman and Wang makes the slow phases five
    times longer, and then no object starts an active phase before `t = 220`. The system has the fast variables
    `oscillators.x`, the slow variables `oscillators.y`, and the inhibitor `inhibitor.z`.

    Args:
        stimulus:
            The lattice of 1 for stimulated and 0 for unstimulated sites, by rows. The default holds two objects.

        epsilon:
            The time scale of the slow variables.

        W:
            The total excitatory weight into a stimulated site, shared among its stimulated neighbours.

        W_z:
            The strength of the global inhibition.

        I_stimulated:
            The external input of a stimulated oscillator.

        I_unstimulated:
            The external input of an unstimulated oscillator.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial states.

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
        - Terman and Wang 1995
        - Wang and Terman 1995
        - Gros 2015
    """

    _topics = ('oscillators', 'synchronization', 'segmentation', 'lattice', 'field')

    def __init__(
        self,
        *,
        stimulus: Sequence[Sequence[float]] = LEGION_OBJECTS,
        epsilon: float = 0.1,
        W: Annotated[float, RealSet.closed_open(0, oo)] = 6.0,
        W_z: float = 1.5,
        I_stimulated: float = 0.2,
        I_unstimulated: float = -0.02,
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
        self.stimulus = stimulus
        self.epsilon = epsilon
        self.W = W
        self.W_z = W_z
        self.I_stimulated = I_stimulated
        self.I_unstimulated = I_unstimulated

    @staticmethod
    def _get_excitation(s: SimpleNamespace) -> Expression:
        """Return the excitation of an oscillator by a stimulated neighbour.

        The neighbour excites it in its active phase.
        """
        active = s.other.m * logistic(s.other.x - s.theta_x, 0, s.kappa)
        excitation: Expression = s.W * s.member.share * s.member.m * active
        return excitation

    @staticmethod
    def _get_exchange(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the excitation of the two oscillators at the ends of a bond, each by the other."""
        get_excitation = LegionSystem._get_excitation
        settings = {'theta_x': s.get_value('theta_x'), 'kappa': s.get_value('kappa'), 'W': s.get_value('W')}
        return [
            DynamicLaw(
                target=s.get_value('oscillators', at='target').x,
                rate=get_excitation(
                    SimpleNamespace(
                        member=s.get_value('oscillators', at='target'),
                        other=s.get_value('oscillators', at='source'),
                        **settings,
                    ),
                ),
            ),
            DynamicLaw(
                target=s.get_value('oscillators', at='source').x,
                rate=get_excitation(
                    SimpleNamespace(
                        member=s.get_value('oscillators', at='source'),
                        other=s.get_value('oscillators', at='target'),
                        **settings,
                    ),
                ),
            ),
        ]

    @staticmethod
    def _get_shares(stimulus: Array) -> Array:
        """Return the share of the total weight of each link into every site.

        The total weight is shared among the stimulated neighbours of the site.
        """
        neighbours = convolve(stimulus, NEAREST, mode='constant')
        return 1.0 / np.maximum(neighbours, 1.0)

    def _build_system(self) -> System:
        """Return the system of a LEGION network."""
        marks = np.asarray(self.stimulus, dtype=float)
        rng = check_random_state(self.random_state)
        oscillators = TermanWangElement(
            'oscillators',
            x=rng.uniform(-2.0, 2.0, marks.shape),
            y=rng.uniform(0.0, 6.0, marks.shape),
            m=marks,
            share=self._get_shares(marks),
            space=LatticeSpace(marks.shape, boundary={'x': ('fixed', SILENT), 'y': 'zero-flux'}),
        )
        excitation = Interaction(
            'excitation',
            space=CellSpace(kind='edges'),
            laws=self._get_exchange,
            constants={'theta_x': -0.5, 'kappa': 0.02, 'W': self.W},
        )
        drive = InhibitorDriveInteraction('drive', inhibitor='inhibitor', oscillators='oscillators')
        inhibition = GlobalInhibitionInteraction(
            'inhibition',
            inhibitor='inhibitor',
            oscillators='oscillators',
            W_z=self.W_z,
        )
        return System(
            self.label,
            components=[
                oscillators,
                InhibitorElement('inhibitor'),
                TermanWangInteraction(
                    'oscillation',
                    target='oscillators',
                    I=np.where(marks > 0, self.I_stimulated, self.I_unstimulated).ravel(),
                    epsilon=self.epsilon,
                ),
                InhibitorDecayInteraction('decay', target='inhibitor'),
                excitation,
                drive,
                inhibition,
            ],
        )


SYSTEM = 'legion'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    LegionSystem(epsilon=0.1, random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(291.0))
)

# %%
# Synchrony within, alternation between
# -------------------------------------
# An oscillator is active while its fast variable is positive. The three sites of the first object should be active
# at the same times, the two sites of the second object at the same times, the two objects never together, and the
# unstimulated sites never.

active = trajectory.get_lattice('oscillators.x') > 0
sites = {'object 1: (0, 0)': (0, 0), 'object 1: (0, 1)': (0, 1), 'object 1: (1, 0)': (1, 0)}
sites |= {'object 2: (2, 3)': (2, 3), 'object 2: (3, 3)': (3, 3), 'unstimulated: (1, 1)': (1, 1)}
fig, ax = plt.subplots(figsize=(9, 3.5))
for row, (i, j) in enumerate(sites.values()):
    ax.fill_between(trajectory.times, row - 0.4, row + 0.4, where=active[:, i, j], step='mid', color=f'C{row // 3}')
ax.set_yticks(range(len(sites)), list(sites))
ax.set_xlabel('time')
overlap = np.sum(active[:, 0, 0] & active[:, 3, 3])
ax.set_title(f'Objects fire in turns; steps with both objects active: {overlap}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, LEGION synchronizes each object, alternates between them and
# keeps the background silent, its coupling interaction equals the coupling written in the element, and the inhibitor
# follows the most active oscillator.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


class _PreviousOscillationInteraction(Interaction):
    """Oscillation with the excitation by the neighbours in the same law, as before the coupling interaction."""

    def __init__(
        self,
        label,
        *,
        target: Role,
        I: Annotated[object, PerMember('target')] = 0.2,
        W=6.0,
        epsilon=0.02,
        gamma=6.0,
        beta=0.1,
        theta_x=-0.5,
        kappa=0.02,
    ):
        super().__init__(label)
        self.target = target
        self.I = I
        self.W = W
        self.epsilon = epsilon
        self.gamma = gamma
        self.beta = beta
        self.theta_x = theta_x
        self.kappa = kappa

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fast variable with its excitation by the neighbours, and the slow recovery."""
        super()._prepare(context)
        s, p = context.get_value(self.target), context
        active = s.m * logistic(s.x - p.get_value('theta_x'), 0, p.get_value('kappa'))
        excitation = p.get_value('W') * s.share * s.m * (laplacian(active) + 4 * active)
        self.laws_ = [
            DynamicLaw(target=s.x, rate=3 * s.x - s.x**3 + 2 - s.y + p.get_value('I') + excitation),
            DynamicLaw(
                target=s.y,
                rate=p.get_value('epsilon') * (p.get_value('gamma') * (1 + tanh(s.x / p.get_value('beta'))) - s.y),
            ),
        ]


def _previous_legion():
    """Return `LegionSystem` with its coupling written in the oscillation, as `laplacian(active) + 4 * active`."""
    system = LegionSystem(random_state=0).prepare().system_
    oscillation = _PreviousOscillationInteraction(
        'oscillation',
        target='oscillators',
        I=system.components[2].I,
        W=LegionSystem().W,
        epsilon=LegionSystem().epsilon,
    )
    interactions = [oscillation, system.components[3], *system.components[5:7]]
    return System(components=[*system.components[:2], *interactions])


check_system(LegionSystem(epsilon=0.1, random_state=0))

run = LegionSystem(epsilon=0.1, random_state=0).prepare().simulate(horizon=_frames(120, 0.5))
active = run.get_values('oscillators.x').reshape(len(run.times), -1) > 0
first, second = active[:, [0, 1, 4]], active[:, [11, 15]]
assert first.mean() > 0.1
assert second.mean() > 0.1
assert (first[:, 0] == first[:, 1]).mean() > 0.97
assert (second[:, 0] == second[:, 1]).mean() > 0.97
after = run.times > 20
assert not (first.any(axis=1) & second.any(axis=1))[after].any()
assert first[after].any()
assert second[after].any()
assert active[:, [2, 3, 5, 6, 7]].mean() < 0.02

run = LegionSystem(random_state=0).prepare().simulate(horizon=_frames(100, 0.5))
active = run.get_values('oscillators.x').reshape(len(run.times), -1) > 0
for sites in ([0, 1, 4], [11, 15]):
    on = active[:, sites].any(axis=1)
    assert (on[1:] & ~on[:-1]).any()

problem = PassCompiler().prepare(LegionSystem(random_state=0).prepare().system_).apply().problem_
previous = PassCompiler().prepare(_previous_legion()).apply().problem_
assert list(problem.states.names) == list(previous.states.names)
rng = np.random.default_rng(0)
for _ in range(200):
    state = rng.uniform(-3.0, 6.0, problem.initial_state.shape)
    rates = problem.drift(0.0, state, problem.initial_constants)
    assert np.abs(rates - previous.drift(0.0, state, previous.initial_constants)).max() < 1e-12

run = LegionSystem(random_state=0).prepare().simulate(horizon=_frames(1.5, 0.5))
expected = _previous_legion().prepare().simulate(horizon=_frames(1.5, 0.5))
assert np.abs(run.get_values('oscillators.x') - expected.get_values('oscillators.x')).max() < 1e-10
assert np.abs(run.get_values('oscillators.y') - expected.get_values('oscillators.y')).max() < 1e-10

oscillators = TermanWangElement(
    'oscillators',
    x=np.array([[2.0, -2.0]]),
    m=np.array([[1.0, 1.0]]),
    space=LatticeSpace((1, 2)),
)
interactions = [
    TermanWangInteraction('oscillation', target='oscillators', epsilon=1e-9),
    InhibitorDecayInteraction('decay', target='inhibitor'),
    InhibitorDriveInteraction('drive', inhibitor='inhibitor', oscillators='oscillators'),
]
system = System(components=[oscillators, InhibitorElement('inhibitor'), *interactions])
inhibitor = system.prepare().simulate(horizon=_frames(0.1, 0.01)).get_values('inhibitor.z')
assert abs(inhibitor[-1] - (1 - np.exp(-0.3))) < 1e-3 * (1 - np.exp(-0.3))
