"""
# Izhikevich neuron

With Izhikevich's parameters for chattering neurons, a constant current makes the neuron fire bursts of fast spikes
separated by silences: the reset potential is high, so each spike is soon followed by another until the recovery
variable has grown enough to stop them.
"""

# %%
# The example builds `IzhikevichSystem` with the chattering parameters `c = -50` and `d = 2` and runs it for 100 ms. The
# observer saves every fourth frame with the default blueprint, whose primary view is the time series of the potential
# and the recovery.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.excitable import SpikeResetInteraction
from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

PEAK = 30.0


class IzhikevichElement(Element):
    """Izhikevich neuron, a quadratic potential `v` and a linear recovery `u`.

    Args:
        label:
            The label of the neuron.

        v:
            The initial potential.

        u:
            The initial recovery.
    """

    def __init__(self, label: str, *, v: float = -65.0, u: float = -13.0) -> None:
        super().__init__(label)
        self.v = v
        self.u = u


class IzhikevichInteraction(Interaction):
    """Izhikevich's quadratic potential and linear recovery of a neuron.

    The potential follows `v' = 0.04 v² + 5 v + 140 - u + I` and the recovery `u' = a (b v - u)`. A spike reset fires
    the neuron.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the neuron, with the potential `v` and the recovery `u`.

        a:
            The time scale of the recovery.

        b:
            The sensitivity of the recovery to the potential.

        I:
            The input current.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, a: float = 0.02, b: float = 0.2, I: float = 10.0) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.I = I

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the quadratic potential and the linear recovery.

        Args:
            context:
                The namespace of the neuron, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        v, u = s.target.v, s.target.u
        self.laws_ = [
            DynamicLaw(target=v, rate=0.04 * v**2 + 5 * v + 140 - u + s.I),
            DynamicLaw(target=u, rate=s.a * (s.b * v - u)),
        ]


class IzhikevichSystem(BaseSystem):
    """The Izhikevich neuron.

    Its four parameters give regular spiking, bursting, chattering, and more.

    The potential follows `v' = 0.04 v² + 5 v + 140 - u + I` and the recovery `u' = a (b v - u)`. When `v` reaches 30 mV
    the neuron spikes, `v` resets to `c`, and `u` grows by `d`. The defaults give regular spiking. The system has the
    potential `neuron.v`, the recovery `neuron.u`, and its spikes as `spike` events.

    Args:
        v:
            The initial membrane potential in mV.

        u:
            The initial recovery variable, or `None` for `b v`.

        a:
            The time scale of the recovery.

        b:
            The sensitivity of the recovery to the potential.

        c:
            The potential after a spike.

        d:
            The increase of the recovery after a spike.

        I:
            The input current.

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
        - Izhikevich 2003
    """

    _topics = ('neuron', 'spiking', 'events', 'bursting')

    def __init__(
        self,
        *,
        v: float = -65.0,
        u: float | None = None,
        a: float = 0.02,
        b: float = 0.2,
        c: float = -65.0,
        d: float = 8.0,
        I: float = 10.0,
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
        self.v = v
        self.u = u
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.I = I

    def _build_system(self) -> System:
        """Return the system of the Izhikevich neuron."""
        neuron = IzhikevichElement('neuron', v=self.v, u=self.b * self.v if self.u is None else self.u)
        membrane = IzhikevichInteraction('membrane', target='neuron', a=self.a, b=self.b, I=self.I)
        spike = SpikeResetInteraction('spike', target='neuron', threshold=PEAK, after=self.c, kicked='u', kick=self.d)
        return System(self.label, elements=[neuron], interactions=[membrane, spike])


SYSTEM = 'izhikevich'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = IzhikevichSystem(c=-50.0, d=2.0, I=10.0).prepare().simulate(observers=[observer], horizon=100)

# %%
# Firing patterns
# ---------------
# The same equations give different firing patterns with different reset parameters. With the default regular
# spiking parameters the intervals between spikes should be long and lengthen as the neuron adapts, while the
# chattering neuron alternates short intervals within a burst and long ones between bursts.

patterns = {'regular spiking (c = -65, d = 8)': (-65.0, 8.0), 'chattering (c = -50, d = 2)': (-50.0, 2.0)}
fig, (traces, intervals) = plt.subplots(1, 2, figsize=(11, 4))
for offset, (label, (c, d)) in enumerate(patterns.items()):
    trajectory = IzhikevichSystem(c=c, d=d, I=10.0).prepare().simulate(horizon=np.arange(2001) * 0.1)
    spikes = np.array([event.time for event in trajectory.events if event.label == 'spike'])
    traces.plot(trajectory.times, trajectory.get_values('neuron.v') - 120 * offset, label=label)
    intervals.plot(np.diff(spikes), 'o-', label=label)
traces.set_xlabel('time (ms)')
traces.set_ylabel('potential (mV, offset)')
traces.set_title('Two firing patterns of one system')
traces.legend(loc='lower right')
intervals.set_yscale('log')
intervals.set_xlabel('spike number')
intervals.set_ylabel('interval to the next spike (ms)')
intervals.set_title('Bursts alternate short and long intervals')
intervals.legend(loc='lower right')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the regular-spiking neuron with input 10 fires periodically
# and records every reset.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(IzhikevichSystem(c=-50.0, d=2.0, I=10.0))

trajectory = IzhikevichSystem(a=0.02, b=0.2, c=-65, d=8, I=10).prepare().simulate(horizon=_frames(400, 0.1))
spikes = [event for event in trajectory.events if event.label == 'spike']
intervals = np.diff([event.time for event in spikes])
assert len(spikes) > 5
assert np.ptp(intervals[2:]) < 0.1
assert all(event.after[0] == -65 and abs(event.after[1] - (event.before[1] + 8)) < 1e-6 for event in spikes)
