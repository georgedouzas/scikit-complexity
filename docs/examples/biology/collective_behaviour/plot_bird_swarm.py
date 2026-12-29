"""
# Bird swarm

Thirty self-propelled birds, each driven to the same speed and held together by a potential that attracts far and
repels near, form a cohesive swarm that organizes itself into a rotating mill or a flock flying in one direction.
"""

# %%
# The example builds `BirdSwarmSystem` with thirty birds started at random. The observer saves every frame with the
# default blueprint, whose primary view shows the birds in the plane.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, exp, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.elements import PointElement
from skcomplex.analysis import alignment
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role, check_random_state


class MorsePotentialInteraction(Interaction):
    """Attraction at long range and repulsion at short range.

    The potential is `U(r) = C_r exp(-r / l_r) - C_a exp(-r / l_a)`, and every member feels the force `-U'(r)` along
    the line of centres from each member within the cutoff, `x_i'' += sum_j -U'(r_ij) (x_i - x_j) / r_ij`. It holds a
    flock of birds, a school of fish, or a swarm of robots together at a spacing.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of members.

        cutoff:
            The distance beyond which pairs do not interact.

        C_a:
            The strength of the attraction.

        l_a:
            The range of the attraction.

        C_r:
            The strength of the repulsion.

        l_r:
            The range of the repulsion.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: Annotated[float, RealSet.open(0, oo)] = 1.0,
        C_a: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        l_a: Annotated[float, RealSet.open(0, oo)] = 2.0,
        C_r: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        l_r: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.C_a = C_a
        self.l_a = l_a
        self.C_r = C_r
        self.l_r = l_r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the force of the members within the cutoff on every member.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, x = context, context.get_value(f'{self.target}.x')
        separation = x - s.get_value(f'{self.target}.other').x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        energy = s.get_value('C_r') * exp(-distance / s.get_value('l_r')) - s.get_value('C_a') * exp(
            -distance / s.get_value('l_a'),
        )
        slope = energy.diff(distance).subs({distance: r})
        force = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': self.cutoff}))
        self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=force)]


class SelfPropulsionInteraction(Interaction):
    """Rayleigh self-propulsion, `x'' = (alpha - beta |x'|²) x'`, which drives points to the speed `sqrt(alpha / beta)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or group.

        alpha:
            The propulsion.

        beta:
            The friction at high speed.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        beta: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the propulsion of the velocity of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x = s.get_value(f'{self.target}.x')
        velocity = x.diff(t)
        self.laws_ = [
            DynamicLaw(
                target=x.diff(t, 2),
                rate=(s.get_value('alpha') - s.get_value('beta') * velocity.dot_product(velocity)) * velocity,
            ),
        ]


class BirdSwarmSystem(BaseSystem):
    """A swarm of self-propelled birds held together by a pair potential.

    The potential attracts far and repels near.

    Every bird is driven to the speed `sqrt(alpha / beta)` and feels the Morse-type potential of every other bird, so
    the swarm stays together and organizes into a flock or a rotating mill. The system has the positions `birds.x` and
    the velocities `birds.x'`.

    Args:
        n_birds:
            The number of birds.

        alpha:
            The propulsion.

        beta:
            The friction at high speed.

        C_a:
            The strength of the attraction.

        l_a:
            The range of the attraction.

        C_r:
            The strength of the repulsion.

        l_r:
            The range of the repulsion.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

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
        - D'Orsogna et al. 2006
        - Gros 2015
    """

    _topics = ('swarms', 'particles', 'active matter', 'self-propulsion')

    def __init__(
        self,
        *,
        n_birds: int = 30,
        alpha: float = 1.0,
        beta: float = 0.5,
        C_a: float = 1.0,
        l_a: float = 2.0,
        C_r: float = 2.0,
        l_r: float = 0.5,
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
        self.n_birds = n_birds
        self.alpha = alpha
        self.beta = beta
        self.C_a = C_a
        self.l_a = l_a
        self.C_r = C_r
        self.l_r = l_r

    def _build_system(self) -> System:
        """Return the birds at random places and velocities held together by a pair potential."""
        rng = check_random_state(self.random_state)
        positions, velocities = rng.uniform(-3.0, 3.0, (self.n_birds, 2)), rng.normal(0.0, 1.0, (self.n_birds, 2))
        plane = ContinuousSpace(n_dim=2)
        birds = PointElement('birds', x=positions, states={"x'": velocities}, n_members=self.n_birds, space=plane)
        potential = MorsePotentialInteraction(
            'flocking',
            target='birds',
            cutoff=10 * self.l_a,
            C_a=self.C_a,
            l_a=self.l_a,
            C_r=self.C_r,
            l_r=self.l_r,
        )
        flight = SelfPropulsionInteraction('flight', target='birds', alpha=self.alpha, beta=self.beta)
        return System(self.label, components=[birds, potential, flight], space=plane)


SYSTEM = 'bird_swarm'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    BirdSwarmSystem(n_birds=30, random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.5)
)

# %%
# Mill or flock
# -------------
# The polar order, the length of the mean heading, is one for a flock, and the milling order, the mean normalized
# angular momentum about the centre, is one for a mill. As the swarm organizes, one of the two should approach one,
# and every bird should approach the preferred speed `sqrt(alpha / beta) = sqrt(2)`.

positions, velocities = trajectory.get_values('birds.x'), trajectory.get_values("birds.x'")
fig, (order, path) = plt.subplots(1, 2, figsize=(11, 4))
polar = alignment(trajectory, kind='mean-vector').order
milling = alignment(trajectory, kind='mean-rotation').order
order.plot(trajectory.times, polar, label='polar order')
order.plot(trajectory.times, milling, label='|milling order|')
order.plot(trajectory.times, np.linalg.norm(velocities, axis=2).mean(axis=1) / np.sqrt(2), label='speed / sqrt(2)')
order.set_ylim(0, 1.1)
order.set_xlabel('time')
order.set_ylabel('order')
order.set_title('The swarm organizes')
order.legend()
path.plot(positions[-40:, :, 0], positions[-40:, :, 1], linewidth=0.7)
path.plot(positions[-1, :, 0], positions[-1, :, 1], 'o', color='black', markersize=3)
path.set_aspect('equal')
path.set_xlabel('x')
path.set_ylabel('y')
path.set_title('Tracks over the last 20 time units')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the swarm reaches the speed `sqrt(alpha / beta)` and stays
# together.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(BirdSwarmSystem(n_birds=30, random_state=0))

run = BirdSwarmSystem(random_state=0).prepare().simulate(horizon=_frames(50, 0.5))
positions, velocities = run.get_values('birds.x')[-1], run.get_values("birds.x'")[-1]
speeds = np.hypot(velocities[:, 0], velocities[:, 1])
assert abs(np.median(speeds) - math.sqrt(2.0)) <= 0.1 * math.sqrt(2.0)
assert np.hypot(*(positions - positions.mean(axis=0)).T).max() < 10.0
