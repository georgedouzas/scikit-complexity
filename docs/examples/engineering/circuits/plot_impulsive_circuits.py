"""
# Impulse-driven RLC circuit

Every two time units a current impulse kicks the circuit, which then rings down until the next kick. After a few
kicks the response repeats exactly from one impulse to the next: a periodic, non-sinusoidal waveform.
"""

# %%
# The example builds `ImpulsiveCircuitsSystem` with `L = C = 1`, `R = 0.1`, and impulses of strength 1 every
# `T = 2`, and runs for 150 time units, long enough for the weak damping to remove the transient. The blueprint
# shows only the response `x`, leaving out its rate and the clock of the impulses.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system, expect_error
from shared.engineering.circuits import KirchhoffVoltageInteraction
from shared.engineering.signals import PulseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class ImpulsiveCircuitsSystem(BaseSystem):
    """An RLC circuit driven by a periodic train of current impulses.

    It follows `L x'' + R x' + x / C = (A / C) Σ δ(t - k T)`. Every impulse is an event that raises the rate of
    change `x'` by `A / (L C)`, and between impulses the circuit rings down freely. The response settles on a periodic,
    non-sinusoidal waveform of period `T`. The system has the response `circuit.x` and its rate `circuit.x'`, kicked by
    the impulses `impulse`, and the voltage law `free` holds the inductance `free.L`, the resistance `free.R`, and the
    capacitance `free.C`.

    Args:
        x:
            The initial value of the response, the current of the coil.

        current:
            The initial rate of change of the response.

        L:
            The inductance.

        R:
            The resistance.

        C:
            The capacitance.

        A:
            The strength of every impulse.

        T:
            The period of the impulses.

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
        - Trzaska 2023
    """

    _topics = ('circuit', 'impulses', 'events', 'hybrid')

    def __init__(
        self,
        *,
        x: float = 0.0,
        current: float = 0.0,
        L: float = 1.0,
        R: float = 0.1,
        C: float = 1.0,
        A: float = 1.0,
        T: float = 2.0,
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
        self.x = x
        self.current = current
        self.L = L
        self.R = R
        self.C = C
        self.A = A
        self.T = T

    def _build_system(self) -> System:
        """Return the circuit, the impulses, and the voltage law of the free circuit."""
        values = {'x': self.x, "x'": self.current}
        kick = {
            "x'": lambda s: s.get_value('circuit.x', order=1)
            + self.A / (s.get_value('free.L') * s.get_value('free.C')),
        }
        return System(
            self.label,
            components=[
                Element('circuit', states=values),
                PulseInteraction('impulse', target='circuit', reset=kick, period=self.T),
                KirchhoffVoltageInteraction('free', target='circuit', state='x', L=self.L, R=self.R, C=self.C),
            ],
        )


SYSTEM = 'impulsive_circuits'

response = rrb.TimeSeriesView(
    origin='/',
    contents=['/circuit/x'],
    name='response x',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    response,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = ImpulsiveCircuitsSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=6)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(1501) * 0.1)

# %%
# The periodic response
# ---------------------
# Right before every impulse the state should converge to the fixed point of the map over one period, so the values of
# `x` and `x'` sampled once per period should settle, and the last periods of the response should lie on each other.

x, rate = trajectory.get_values('circuit.x'), trajectory.get_values("circuit.x'")
per_period = round(2.0 / 0.1)
starts = np.arange(1, len(x) // per_period) * per_period - 1
fig, (strobe, shape) = plt.subplots(1, 2, figsize=(10, 4))
strobe.plot(np.arange(len(starts)), x[starts], 'o-', label='x')
strobe.plot(np.arange(len(starts)), rate[starts], 's-', label="x'")
strobe.set_xlabel('period')
strobe.set_ylabel('value just before the impulse')
strobe.set_title('The stroboscopic state converges')
strobe.legend()
phase = np.arange(per_period) * 0.1
for index in range(len(starts) - 5, len(starts)):
    shape.plot(phase, x[starts[index] + 1 : starts[index] + 1 + per_period], linewidth=1)
shape.set_xlabel('time since the impulse')
shape.set_ylabel('x')
shape.set_title('The last five periods coincide')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, every impulse fires once per period and raises the rate by
# `A / (L C)`, and the pulses of `shared.engineering.signals` fire at given or periodic times.

check_system(ImpulsiveCircuitsSystem())


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


run = ImpulsiveCircuitsSystem(A=0.5, L=2.0, C=0.5, T=2.0).prepare().simulate(horizon=_horizon(10, 0.05))
rate = run.names.index("circuit.x'")
events = [event for event in run.events if event.label == 'impulse']
assert [round(event.time, 6) for event in events] == [2.0, 4.0, 6.0, 8.0, 10.0][: len(events)]
assert len(events) >= 4
assert all(np.isclose(event.after[rate] - event.before[rate], 0.5) for event in events)


class _DecayInteraction(Interaction):
    """Decay of the amount `c` at rate 1."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        c = context.get_value(f'{self.target}.c')
        self.laws_ = [DynamicLaw(target=c.diff(context.get_value('time')), rate=-c)]


class _CoastInteraction(Interaction):
    """Motion of `x` without force, `x'' = 0`."""

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(target=context.get_value(f'{self.target}.x').diff(context.get_value('time'), 2), rate=0),
        ]


def _run_pulses(pulse, until):
    """Return the trajectory of a decaying amount with pulses."""
    body = Element('body', states={'c': 0.0})
    system = System(components=[body, _DecayInteraction('decay', target='body'), pulse])
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.25 / 2, 0.25))


def _dose(**arguments):
    """Return pulses that add one unit to the amount."""
    return PulseInteraction('dose', target='body', reset={'c': lambda s: s.get_value('body.c') + 1.0}, **arguments)


# Pulses at given times add their unit at exactly those times.
run = _run_pulses(_dose(times=(1.0, 2.5)), 4.0)
np.testing.assert_allclose([event.time for event in run.events], [1.0, 2.5], atol=1e-6)
assert np.isclose(run.get_values('body.c')[-1], np.exp(-(4.0 - 2.5)) * (1 + np.exp(-1.5)), rtol=1e-3)

# Three periodic pulses from time 1 with period 2 fire at 1, 3, and 5, and then stop.
run = _run_pulses(_dose(start=1.0, period=2.0, count=3), 10.0)
np.testing.assert_allclose([event.time for event in run.events], [1.0, 3.0, 5.0], atol=1e-6)
assert all(event.label == 'dose' for event in run.events)

# Periodic pulses without a count fire at every period after the initial time.
run = _run_pulses(_dose(period=1.5), 7.0)
np.testing.assert_allclose([event.time for event in run.events], [1.5, 3.0, 4.5, 6.0], atol=1e-6)

# Pulses on a group set every member from its own state.
bodies = Element('bodies', states={'c': [0.0, 1.0, 2.0]}, constants={'n_members': 3})
dose = PulseInteraction('dose', target='bodies', reset={'c': lambda s: s.get_value('bodies.c') + 1.0}, times=(1.0,))
decay = _DecayInteraction('decay', target='bodies')
run = System(components=[bodies, decay, dose]).prepare().simulate(horizon=_horizon(2, 0.25))
expected = (np.array([0.0, 1.0, 2.0]) * np.exp(-1.0) + 1.0) * np.exp(-1.0)
np.testing.assert_allclose(run.get_values('bodies.c')[-1], expected, rtol=1e-3)

# A pulse on `x'` at time 1 sets a body at rest moving, so it travels 2 by time 3.
kick = PulseInteraction(
    'kick',
    target='body',
    reset={"x'": lambda s: s.get_value('body.x', order=1) + 1.0},
    times=(1.0,),
)
coasting = System(
    components=[Element('body', states={'x': 0.0}), _CoastInteraction('coast', target='body'), kick],
)
assert np.isclose(coasting.prepare().simulate(horizon=_horizon(3, 0.5)).get_values('body.x')[-1], 2.0)

# Pulses without states, without times, or with a bad period or count raise errors.
for arguments, match in [
    ({'reset': {}, 'times': (1.0,)}, 'Map state names'),
    ({'reset': {'c': 1.0}, 'times': (1.0,)}, 'Map state names'),
    ({'reset': {'c': lambda s: 0.0}}, 'have no time'),
    ({'reset': {'c': lambda s: 0.0}, 'period': 0.0}, 'positive number'),
    ({'reset': {'c': lambda s: 0.0}, 'period': 1.0, 'count': 0}, 'positive integer'),
]:
    with expect_error(ValidationError, match):
        PulseInteraction('dose', target='body', **arguments).prepare()
