"""
# Delayed car following

The lead car speeds up and slows down gently, and every follower reacts to the car ahead one second late. The delay
amplifies the oscillation from car to car, so the last cars of the chain swing their speeds far more than the leader.
"""

# %%
# The example builds `DelayedCarFollowingSystem` with eight cars, a lead car oscillating by 10% around speed 1 at
# `omega = 0.5`, and the reaction time `T = 1`, and runs for 60 time units. The blueprint shows the speeds of all cars
# in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import cos, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.engineering.traffic import CarElement
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.enums import FormKind
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role


class LeadCarInteraction(Interaction):
    """Swing of the speed of a lead car about a cruising speed `u`.

    The speed `x'` follows `u (1 - amplitude sin(omega t))`, so the acceleration is
    `x'' = -u amplitude omega cos(omega t)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the lead car.

        u:
            The cruising speed.

        amplitude:
            The relative amplitude of the swing.

        omega:
            The angular frequency of the swing.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        u: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        amplitude: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.u = u
        self.amplitude = amplitude
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forced swing of the speed of the lead car.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.x').diff(t, 2),
                rate=-s.get_value('u')
                * s.get_value('amplitude')
                * s.get_value('omega')
                * cos(s.get_value('omega') * t),
            ),
        ]


class DelayedFollowingInteraction(Interaction):
    """Acceleration of a follower car by the speed difference to its leader.

    Both cars are seen a reaction time late. The speed of the follower follows the Gazis-Herman-Rothery law
    `x_f''(t) = λ (x_l' - x_f')(t - T) / (x_l - x_f)(t - T)^m` of the sensitivity `λ`, the reaction time `T`, and the
    power `m` of the gap. The reaction time `T = 0` gives the undelayed model, an ordinary differential equation.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the follower car.

        leader:
            The path of the car ahead of the follower.

        reaction:
            The sensitivity `λ`.

        T:
            The reaction time, 0 for the undelayed model.

        power:
            The power `m` of the gap.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        leader: Role,
        reaction: Annotated[float, RealSet.open(0, oo)] = 1.0,
        T: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        power: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.leader = leader
        self.reaction = reaction
        self.T = T
        self.power = power

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the response of the follower to its leader, delayed unless the reaction time is 0.

        Args:
            context:
                The namespace of the cars, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        leader, follower = s.get_value(f'{self.leader}.x'), s.get_value(f'{self.target}.x')
        seen = t - s.get_value('T') if self.T else t
        gap = (leader - follower)(t=seen)
        approach = (leader.diff(t) - follower.diff(t))(t=seen)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=follower.diff(t, 2),
                rate=s.get_value('reaction') * approach / gap ** s.get_value('power'),
            ),
        ]


class DelayedCarFollowingSystem(BaseSystem):
    """A chain of cars that react to the speed difference to the car ahead.

    They react after a reaction time. Car `j + 1` follows car `j` as `x''_{j+1}(t) = λ Δv(t - T) / Δx(t - T)^power`,
    where `Δv` and `Δx` are the speed and position differences to the car ahead. The lead car drives at
    `u (1 - amplitude sin(ω t))`. Oscillations grow along the chain when `ω < 2 λ sin(ω T)` for the linear system,
    `power = 0`. The reaction time `T = 0` gives the undelayed Gazis-Herman-Rothery model, an ordinary differential
    system. The system has the lead car `car_0` and the cars `car_<j>` behind it, with positions `x` and speeds
    `x'`.

    Args:
        n_cars:
            The number of cars, the lead car included.

        spacing:
            The initial distance between neighbouring cars.

        u:
            The mean speed of the lead car.

        amplitude:
            The relative amplitude of the speed oscillation of the lead car.

        omega:
            The angular frequency of the speed oscillation of the lead car.

        reaction:
            The reaction constant `λ`.

        T:
            The reaction time, 0 for the undelayed model.

        power:
            The power of the distance in the reaction, 0 for the linear system.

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
        - Gros 2015
        - Chandler, Herman, and Montroll 1958
    """

    _topics = ('traffic', 'delay', 'car following', 'instability')

    def __init__(
        self,
        *,
        n_cars: int = 8,
        spacing: float = 10.0,
        u: float = 1.0,
        amplitude: float = 0.1,
        omega: float = 0.5,
        reaction: float = 1.0,
        T: float = 1.0,
        power: float = 0.0,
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
        self.n_cars = n_cars
        self.spacing = spacing
        self.u = u
        self.amplitude = amplitude
        self.omega = omega
        self.reaction = reaction
        self.T = T
        self.power = power

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        cars = [
            CarElement(f'car_{index}', -index * self.spacing, states={"x'": self.u}) for index in range(self.n_cars)
        ]
        lead = LeadCarInteraction('lead', target='car_0', u=self.u, amplitude=self.amplitude, omega=self.omega)
        followers = [
            DelayedFollowingInteraction(
                f'follow_{index}',
                target=f'car_{index}',
                leader=f'car_{index - 1}',
                reaction=self.reaction,
                T=self.T,
                power=self.power,
            )
            for index in range(1, self.n_cars)
        ]
        return System(self.label, components=[*cars, lead, *followers])


SYSTEM = 'delayed_car_following'

speeds = rrb.TimeSeriesView(
    origin='/',
    contents=[f"/car_{car}/x\\'" for car in range(8)],
    name='speeds',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    speeds,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = DelayedCarFollowingSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(121) * 0.5, observers=[observer])

# %%
# Growth along the chain
# ----------------------
# For the linear system the oscillation grows from car to car when `omega < 2 lambda sin(omega T)`. With `lambda = 1`,
# `T = 1`, and `omega = 0.5`, `2 sin(0.5) = 0.96 > 0.5`, so the amplitude should grow along the chain. A shorter
# reaction time `T = 0.2` gives `0.40 < 0.5`, so the amplitude should decay instead.

fig, ax = plt.subplots(figsize=(6, 4.5))
for delay, label in [(1.0, 'T = 1, unstable chain'), (0.2, 'T = 0.2, stable chain')]:
    run = DelayedCarFollowingSystem(T=delay).prepare().simulate(horizon=np.arange(241) * 0.5)
    late = run.times > 60
    amplitudes = [np.ptp(run.get_values(f"car_{car}.x'")[late]) / 2 for car in range(8)]
    ax.semilogy(range(8), amplitudes, 'o-', label=label)
ax.set_xlabel('car in the chain (0 is the leader)')
ax.set_ylabel('amplitude of the speed oscillation')
ax.set_title('The delay amplifies the oscillation along the chain')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, oscillations grow along the chain when the reaction time
# makes it unstable and decay otherwise, a reaction time of 0 gives an ODE, and a negative one is refused.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _cars(trajectory, n_cars, variable):
    """Return a variable of every car as an array of shape (frames, cars)."""
    return np.array([trajectory.get_values(f'car_{index}.{variable}') for index in range(n_cars)]).T


check_system(DelayedCarFollowingSystem())

# Check that oscillations grow along the chain when `omega < 2 reaction sin(omega T)` and decay otherwise.
for reaction, grows in [(1.0, True), (0.3, False)]:
    trajectory = DelayedCarFollowingSystem(n_cars=5, reaction=reaction).prepare().simulate(horizon=_horizon(60, 0.5))
    amplitudes = np.ptp(_cars(trajectory, 5, "x'")[60:], axis=0)
    assert (amplitudes[-1] > amplitudes[0]) == grows

# Check that a reaction time of 0 gives an ODE that matches the chain with a reaction time of 1e-3.
undelayed = DelayedCarFollowingSystem(n_cars=3, T=0.0).prepare().simulate(horizon=20)
delayed = DelayedCarFollowingSystem(n_cars=3, T=1e-3).prepare().simulate(horizon=20)
assert undelayed.problem.form == FormKind.ODE
np.testing.assert_allclose(_cars(undelayed, 3, 'x'), _cars(delayed, 3, 'x'), rtol=0, atol=1e-2)

# Check that a negative reaction time is refused with the domain of `T`.
with expect_error(ValidationError, r'T = -1.0 is not in its domain \[0, \+oo\)'):
    DelayedCarFollowingSystem(n_cars=3, T=-1.0).prepare()
