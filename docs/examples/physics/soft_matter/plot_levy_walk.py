"""
# Lévy walk

The walkers fly in straight lines at constant speed and turn at random times. The flight times have no variance, so a
few walkers make very long flights and the cloud spreads faster than diffusion, with long straight arms.
"""

# %%
# The example builds `LevyWalkSystem` with 500 walkers in the plane, whose flight times have the tail `tau^(-5/2)`, and
# simulates it to time 500. Rate laws move the walkers between turns, and the solver stops every walker at its own
# turns. The observer saves every frame with the default blueprint, whose primary view shows the walkers.

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, JumpLaw, RateLaw
from skcomplex.components.laws.utils import draw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

LEVY_WALK_SOLVER = RungeKuttaSolver(dt=0.5)


class LevyWalkerElement(Element):
    """Walkers at the positions `x` that fly with the velocities `v`.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one row per walker or shared.

        v:
            The initial velocity, one row per walker or shared.

        n_members:
            The number of walkers, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        v: object = (0.0, 0.0),
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.v = v


class LevyFlightTimeInteraction(Interaction):
    """Flights at constant speed in random directions that last power-law flight times.

    The position `x` moves with the velocity `v`, and after a flight time `tau0 r^(-1 / sigma)` for `r` uniform the
    velocity turns to a uniformly random direction at the speed `speed`. It is a bacterium that runs and tumbles, a
    tracer in a turbulent flow, or the gaze of an eye that scans a scene.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

        sigma:
            The tail exponent of the flight times, between 1 and 2 for superdiffusion.

        tau0:
            The shortest flight time.

        speed:
            The speed of every flight.
    """

    _law_classes = (RateLaw, JumpLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        sigma: Annotated[float, RealSet.open(0, oo)] = 1.5,
        tau0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        speed: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.sigma = sigma
        self.tau0 = tau0
        self.speed = speed

    def _get_direction(self, size: int) -> list[Expression]:
        """Return a unit vector of uniformly random direction, drawn from standard normal components."""
        components = [draw(f'direction{index}', 'norm') for index in range(size)]
        length = sqrt(sum(component**2 for component in components))
        return [component / length for component in components]

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flight of the positions and the turns of the velocities of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x, v = s.target.x, s.target.v
        waiting = draw('flight', 'pareto', b=s.sigma, scale=s.tau0)
        directions = self._get_direction(len(list(v)))
        reset = {item: s.speed * direction for item, direction in zip(v, directions, strict=True)}
        self.laws_ = [
            DynamicLaw(target=x, rate=v),
            DynamicLaw(jumps={self.label: {'waiting': waiting, 'reset': reset}}),
        ]


class LevyWalkSystem(BaseSystem):
    """The Lévy walk.

    Flights at constant speed in random directions last times with the tail `tau^(-1 - sigma)`.

    For `1 < sigma < 2` the flight times have a mean but no variance, so long flights dominate and the ensemble mean
    squared displacement grows as `t^(3 - sigma)`, faster than Brownian motion and slower than ballistic motion. The
    system has the positions `walkers.x`, the velocities `walkers.v`, and the turn count `turns.renewals`.

    Args:
        n_walkers:
            The number of independent walkers.

        sigma:
            The tail exponent of the flight times.

        tau0:
            The shortest flight time.

        speed:
            The speed of every flight.

        n_dim:
            The number of dimensions.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the directions of the first flights.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Zaburdaev, Denisov, and Klafter 2015
        - Shlesinger, West, and Klafter 1987
    """

    _topics = ('anomalous diffusion', 'renewal process', 'superdiffusion', 'random walk')

    def __init__(
        self,
        *,
        n_walkers: int = 500,
        sigma: float = 1.5,
        tau0: float = 1.0,
        speed: float = 1.0,
        n_dim: int = 2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = LEVY_WALK_SOLVER,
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
        self.n_walkers = n_walkers
        self.sigma = sigma
        self.tau0 = tau0
        self.speed = speed
        self.n_dim = n_dim

    def _build_system(self) -> System:
        """Return the system of walkers that fly at constant speed for power-law flight times."""
        directions = check_random_state(self.random_state).standard_normal((self.n_walkers, self.n_dim))
        velocities = self.speed * directions / np.linalg.norm(directions, axis=1, keepdims=True)
        walkers = LevyWalkerElement(
            'walkers',
            x=np.zeros((self.n_walkers, self.n_dim)),
            v=velocities,
            n_members=self.n_walkers,
        )
        turns = LevyFlightTimeInteraction(
            'turns',
            target='walkers',
            sigma=self.sigma,
            tau0=self.tau0,
            speed=self.speed,
        )
        return System(
            self.label,
            elements=[walkers],
            interactions=[turns],
            space=ContinuousSpace(n_dim=self.n_dim),
        )


SYSTEM = 'levy_walk'

system = LevyWalkSystem(n_walkers=500, sigma=1.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 2.5, observers=[observer])

# %%
# Superdiffusion and ballistic flights
# ------------------------------------
# For flight times of tail exponent `1 < sigma < 2`, the ensemble mean squared displacement grows as `t^(3 - sigma)`,
# here `t^1.5`, between diffusion and ballistic motion. The curve should follow the dashed line of slope 1.5 at long
# times. Between two turns a walker moves in a straight line, so its position at a turn is the position at the previous
# turn plus the velocity times the flight time, which the renewal records confirm to rounding error.

times = trajectory.times[1:]
squared = np.mean(np.sum(trajectory.get_values('walkers.x')[1:] ** 2, axis=-1), axis=1)
late = times > 50
slope = np.polyfit(np.log(times[late]), np.log(squared[late]), 1)[0]
turns = [
    (time, before, after)
    for record in trajectory.events
    for time, member, before, after in zip(record.times, record.members, record.before, record.after, strict=True)
    if member == 0
]
errors = [
    np.max(np.abs(later[:2] - (earlier[:2] + earlier[2:] * (end - start))))
    for (start, _, earlier), (end, later, _) in itertools.pairwise(turns)
]
fig, (displacement, path) = plt.subplots(1, 2, figsize=(10, 4))
displacement.loglog(times, squared, label=f'trajectory, slope {slope:.2f} after t = 50')
displacement.loglog(times, squared[-1] * (times / times[-1]) ** 1.5, '--', color='black', label='slope 1.5')
displacement.loglog(times, squared[-1] * (times / times[-1]), ':', color='gray', label='diffusion, slope 1')
displacement.set_xlabel('time t')
displacement.set_ylabel('ensemble mean squared displacement')
displacement.set_title('Superdiffusion, <x^2> ~ t^(3 - sigma)')
displacement.legend()
path.plot(trajectory.get_values('walkers.x')[:, 0, 0], trajectory.get_values('walkers.x')[:, 0, 1])
path.plot([0.0], [0.0], 'o', color='black')
path.set_xlabel('x')
path.set_ylabel('y')
path.set_title(f'Straight flights of one walker, largest error {max(errors, default=0.0):.1e}')
path.axis('equal')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the walkers superdiffuse as `t^(3 - sigma)`.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(LevyWalkSystem(n_walkers=500, sigma=1.5, random_state=0))


def _exponent(trajectory, name, start):
    """Return the scaling exponent of the ensemble mean squared displacement after a time."""
    times = trajectory.times
    squared = np.mean(np.sum(trajectory.get_values(name) ** 2, axis=-1), axis=1)
    late = times > start
    return np.polyfit(np.log(times[late]), np.log(squared[late]), 1)[0]


# Check that 2000 walkers with flight-time exponent 1.5 run to time 2000 spread as `t^(3 - sigma)`.
system = LevyWalkSystem(
    n_walkers=2000,
    sigma=1.5,
    n_dim=1,
    solver=RungeKuttaSolver(dt=1.0),
    random_state=0,
).prepare()
trajectory = system.simulate(horizon=_horizon(2000, 20))
np.testing.assert_allclose(_exponent(trajectory, 'walkers.x', 100), 1.5, rtol=0, atol=0.1)
