"""
# Hodgkin-Huxley neuron

A constant current makes the Hodgkin-Huxley neuron fire a regular train of action potentials: the sodium channels
open and the potential shoots up to about +40 mV, then the potassium channels open and pull it back below rest.
"""

# %%
# The example builds `HodgkinHuxleySystem` with a current of 10 µA/cm², above the threshold of periodic firing, and runs
# it for 50 ms. The observer saves every second frame with the default blueprint, whose primary view is the time series
# of the potential and the gates.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

type GateRates = dict[str, tuple[Expression, Expression]]


class HodgkinHuxleyElement(Element):
    """Squid giant axon membrane of Hodgkin and Huxley.

    The membrane has sodium, potassium, and leak currents.

    The potential follows `C v' = I - g_Na m³ h (v - E_Na) - g_K n⁴ (v - E_K) - g_L (v - E_L)`, and each gate `x` of
    `n`, `m`, and `h` relaxes as `x' = alpha_x(v) (1 - x) - beta_x(v) x`, in the modern convention with rest near -65
    mV. Upward crossings of 0 mV are recorded as `spike` events. Units are mV, ms, mS/cm², and µA/cm². The element holds
    the states and has no laws of its own. The current, gating, and crossing interactions of `HodgkinHuxleySystem` hold
    the constants.

    Args:
        label:
            The label of the neuron.

        v:
            The initial membrane potential.

        n:
            The initial potassium activation.

        m:
            The initial sodium activation.

        h:
            The initial sodium inactivation.
    """

    def __init__(
        self,
        label: str,
        *,
        v: float = -65.0,
        n: Annotated[float, RealSet.closed_open(0, oo)] = 0.3177,
        m: Annotated[float, RealSet.closed_open(0, oo)] = 0.0529,
        h: Annotated[float, RealSet.closed_open(0, oo)] = 0.5961,
    ) -> None:
        super().__init__(label)
        self.v = v
        self.n = n
        self.m = m
        self.h = h


class HodgkinHuxleySystem(BaseSystem):
    """The Hodgkin-Huxley neuron.

    Its sodium and potassium channels produce action potentials.

    The gates start at their steady state at the initial potential, and the current is switched on at the start. A
    constant current above about 6.2 µA/cm² makes the neuron fire periodically, and a weaker one gives at most a few
    spikes before it settles. The system has the potential `neuron.v`, the gates `neuron.n`, `neuron.m`, and `neuron.h`,
    and its spikes as `spike` events.

    Args:
        v:
            The initial membrane potential in mV.

        I:
            The applied current in µA/cm².

        C:
            The membrane capacitance in µF/cm².

        g_na:
            The maximal sodium conductance in mS/cm².

        g_k:
            The maximal potassium conductance in mS/cm².

        g_l:
            The leak conductance in mS/cm².

        e_na:
            The sodium reversal potential.

        e_k:
            The potassium reversal potential.

        e_l:
            The leak reversal potential.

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
        - Hodgkin and Huxley 1952
        - Rinzel and Miller 1980
        - Trzaska 2023
        - arXiv:2112.12147
    """

    _topics = ('neuron', 'excitability', 'spiking', 'conductance')

    def __init__(
        self,
        *,
        v: float = -65.0,
        I: float = 10.0,
        C: float = 1.0,
        g_na: float = 120.0,
        g_k: float = 36.0,
        g_l: float = 0.3,
        e_na: float = 50.0,
        e_k: float = -77.0,
        e_l: float = -54.387,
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
        self.I = I
        self.C = C
        self.g_na = g_na
        self.g_k = g_k
        self.g_l = g_l
        self.e_na = e_na
        self.e_k = e_k
        self.e_l = e_l

    @staticmethod
    def _get_gate_rates(v: Expression) -> GateRates:
        """Return the opening and closing rates per ms of the gates `n`, `m`, and `h`.

        The rates are at a potential in mV.
        """
        return {
            'n': (0.01 * (v + 55) / (1 - exp(-(v + 55) / 10)), 0.125 * exp(-(v + 65) / 80)),
            'm': (0.1 * (v + 40) / (1 - exp(-(v + 40) / 10)), 4 * exp(-(v + 65) / 18)),
            'h': (0.07 * exp(-(v + 65) / 20), 1 / (1 + exp(-(v + 35) / 10))),
        }

    def _get_gate_kinetics(self, gate: str) -> Callable[[SimpleNamespace], list[DynamicLaw]]:
        """Return the rate `alpha(v) (1 - x) - beta(v) x` of a gate `x`.

        The rate is a function of the namespace of the neuron.
        """

        def kinetics(s: SimpleNamespace) -> list[DynamicLaw]:
            opening, closing = self._get_gate_rates(s.target.v)[gate]
            x = getattr(s.target, gate)
            return [DynamicLaw(target=x, rate=opening * (1 - x) - closing * x)]

        return kinetics

    def _get_resting_gates(self, v: float) -> dict[str, float]:
        """Return the steady-state opening of every gate at a fixed potential in mV."""
        return {
            gate: float(opening / (opening + closing)) for gate, (opening, closing) in self._get_gate_rates(v).items()
        }

    def _build_system(self) -> System:
        """Return the system of the Hodgkin-Huxley neuron."""
        gates = self._get_resting_gates(self.v)
        return System(
            self.label,
            components=[
                HodgkinHuxleyElement(
                    'neuron',
                    v=self.v,
                    n=gates['n'],
                    m=gates['m'],
                    h=gates['h'],
                ),
                Interaction(
                    'applied_current',
                    roles={'target': 'neuron'},
                    constants={'I': self.I, 'C': self.C},
                    laws=lambda s: [
                        DynamicLaw(target=s.get_value('neuron.v'), rate=s.get_value('I') / s.get_value('C')),
                    ],
                ),
                Interaction(
                    'sodium_current',
                    roles={'target': 'neuron'},
                    constants={'g_na': self.g_na, 'e_na': self.e_na, 'C': self.C},
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('neuron.v'),
                            rate=-s.get_value('g_na')
                            * s.get_value('neuron.m') ** 3
                            * s.get_value('neuron.h')
                            * (s.get_value('neuron.v') - s.get_value('e_na'))
                            / s.get_value('C'),
                        ),
                    ],
                ),
                Interaction(
                    'potassium_current',
                    roles={'target': 'neuron'},
                    constants={'g_k': self.g_k, 'e_k': self.e_k, 'C': self.C},
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('neuron.v'),
                            rate=-s.get_value('g_k')
                            * s.get_value('neuron.n') ** 4
                            * (s.get_value('neuron.v') - s.get_value('e_k'))
                            / s.get_value('C'),
                        ),
                    ],
                ),
                Interaction(
                    'leak_current',
                    roles={'target': 'neuron'},
                    constants={'g_l': self.g_l, 'e_l': self.e_l, 'C': self.C},
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('neuron.v'),
                            rate=-s.get_value('g_l')
                            * (s.get_value('neuron.v') - s.get_value('e_l'))
                            / s.get_value('C'),
                        ),
                    ],
                ),
                *[
                    Interaction(f'{gate}_gating', roles={'target': 'neuron'}, laws=self._get_gate_kinetics(gate))
                    for gate in ('n', 'm', 'h')
                ],
                Interaction(
                    'spike',
                    roles={'target': 'neuron'},
                    laws=lambda s: [
                        DynamicLaw(
                            events={
                                'spike': {
                                    'when': SR(s.get_value('neuron.v')),
                                    'reset': None,
                                    'direction': 1,
                                    'stop': False,
                                },
                            },
                        ),
                    ],
                ),
            ],
        )


SYSTEM = 'hodgkin_huxley'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = HodgkinHuxleySystem(I=10.0).prepare().simulate(horizon=np.arange(501) * 0.1, observers=[observer])

# %%
# Gates and the firing rate
# -------------------------
# During each spike the sodium activation `m` rises first, then the sodium inactivation `h` falls and the potassium
# activation `n` rises, which ends the spike. The spikes should be evenly spaced, with the period of about 14.6 ms
# Hodgkin and Huxley's neuron has at this current.

spikes = np.array([event.time for event in trajectory.events if event.label == 'spike'])
fig, (potential, gates) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
potential.plot(trajectory.times, trajectory.get_values('neuron.v'))
potential.plot(spikes, np.full_like(spikes, 50.0), 'v', color='black', label='spike events')
potential.set_ylabel('potential (mV)')
potential.set_title(f'{spikes.size} spikes, mean interval {np.diff(spikes).mean():.1f} ms')
potential.legend()
for gate in ['m', 'h', 'n']:
    gates.plot(trajectory.times, trajectory.get_values(f'neuron.{gate}'), label=gate)
gates.set_xlabel('time (ms)')
gates.set_ylabel('gate opening')
gates.set_title('Sodium (m, h) and potassium (n) gates')
gates.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the neuron fires periodically above a threshold current
# within 10% of the published 6.2.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _spike_times(trajectory):
    """Return the times of the spike events of a trajectory."""
    return np.array([event.time for event in trajectory.events if event.label == 'spike'])


TOLERANCE = 0.1
HODGKIN_HUXLEY_THRESHOLD = 6.2

check_system(HodgkinHuxleySystem(I=10.0))

trajectory = HodgkinHuxleySystem(I=10.0).prepare().simulate(horizon=_frames(100, 0.5))
intervals = np.diff(_spike_times(trajectory))[1:]
assert len(intervals) >= 4
assert np.ptp(intervals) < 0.01 * intervals.mean()
below = (
    HodgkinHuxleySystem(I=(1 - TOLERANCE) * HODGKIN_HUXLEY_THRESHOLD)
    .prepare()
    .system_.prepare()
    .simulate(horizon=_frames(150, 0.5))
)
above = (
    HodgkinHuxleySystem(I=(1 + TOLERANCE) * HODGKIN_HUXLEY_THRESHOLD)
    .prepare()
    .system_.prepare()
    .simulate(horizon=_frames(150, 0.5))
)
assert len(_spike_times(below)) <= 1
assert len(_spike_times(above)) >= 6
