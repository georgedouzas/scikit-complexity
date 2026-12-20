"""
# Delayed oscillator of El Niño

The sea surface temperature of the eastern Pacific grows by local feedback until the delayed return of reflected ocean
waves turns it around, so it swings regularly between El Niño, a warm anomaly, and La Niña, a cold one.
"""

# %%
# The example builds `ENSOSystem` with the delayed feedback `alpha = 0.75` and the delay of six time
# units, starting from a small warm anomaly. The default blueprint shows the anomaly in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.core.analysis import spectrum
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class DelayedOscillatorInteraction(Interaction):
    """Local growth and delayed feedback of a temperature anomaly.

    The anomaly `T` of the target follows `T' = T - T^3 - alpha T(t - delta)`, a growth saturated by the cube and
    damped by its own value a delay `delta` earlier.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the anomaly.

        alpha:
            The strength of the delayed negative feedback.

        delta:
            The delay of the feedback.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, alpha: float = 0.75, delta: float = 6.0) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.delta = delta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the anomaly with its delayed feedback.

        Args:
            context:
                The namespace of the anomaly, the time `t`, and the parameters.
        """
        super()._prepare(context)
        T, t = context.target.T, context.t
        self.laws_ = [RateLaw(T.diff(t), T - T**3 - context.alpha * T(t=t - context.delta))]


class ENSOSystem(BaseSystem):
    """The delayed oscillator of El Niño of Suarez and Schopf.

    The oscillator is `dT/dt = T - T^3 - alpha T(t - delta)`.

    The sea surface temperature anomaly of the eastern Pacific grows by local feedback and is damped by the delayed
    return of oceanic waves reflected at the western boundary. For `alpha < 1` and a long enough delay the warm and cold
    states lose stability to an oscillation between El Niño and La Niña. The history before the start is the initial
    anomaly. The system has the anomaly `pacific.T`.

    Args:
        T:
            The initial temperature anomaly, also its history.

        alpha:
            The strength of the delayed negative feedback.

        delta:
            The delay of the wave transit.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Suarez and Schopf 1988
        - Battisti and Hirst 1989
        - Ghil and Lucarini 2020
    """

    _topics = ('delay', 'oscillation', 'El Niño', 'ENSO')

    def __init__(
        self,
        *,
        T: float = 0.1,
        alpha: float = 0.75,
        delta: float = 6.0,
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
        self.T = T
        self.alpha = alpha
        self.delta = delta

    def _build_system(self) -> System:
        """Return the system of the anomaly of the eastern Pacific and its delayed feedback."""
        return System(
            self.label,
            elements=[Element('pacific', values={'T': self.T})],
            interactions=[
                DelayedOscillatorInteraction('oscillator', target='pacific', alpha=self.alpha, delta=self.delta),
            ],
        )


SYSTEM = 'enso'

system = ENSOSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.5, observers=[observer])

# %%
# A limit cycle with one period
# -----------------------------
# Plotted against its delayed value, the anomaly should trace one closed loop once the oscillation is established, and
# its power spectrum should have a sharp peak at the period of the oscillation, nearly three times the delay, with
# harmonics at its multiples.

anomaly = trajectory.get_values('pacific.T')
shift = int(6.0 / 0.5)
settled = slice(len(anomaly) // 2, None)
power = spectrum(anomaly[settled], kind_params={'dt': 0.5})
frequencies, density = power.frequencies, power.power[0]
peak = frequencies[1:][np.argmax(density[1:])]
fig, (loop, spectrum_axes) = plt.subplots(1, 2, figsize=(10, 4))
loop.plot(anomaly[settled][shift:], anomaly[settled][:-shift])
loop.set_xlabel('anomaly T(t)')
loop.set_ylabel('delayed anomaly T(t - delta)')
loop.set_title('One closed loop')
spectrum_axes.semilogy(frequencies[1:], density[1:])
spectrum_axes.axvline(peak, color='black', linestyle='--', label=f'period {1 / peak:.1f}')
spectrum_axes.set_xlabel('frequency')
spectrum_axes.set_ylabel('power spectral density')
spectrum_axes.set_title('Power spectrum of the anomaly')
spectrum_axes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the delayed oscillator alternates between El Niño
# and La Niña with a period above twice the delay.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


def _sign_changes(values):
    """Return the number of times a series changes sign."""
    return int((np.diff(np.sign(values)) != 0).sum())


check_system(ENSOSystem())
anomaly = _run_default(ENSOSystem(), until=200.0, dt=0.5).get_values('pacific.T')[100:]
changes = _sign_changes(anomaly)
assert changes >= 6
assert 150.0 / (changes / 2) > 2 * 6.0
assert anomaly.max() > 1.0
assert anomaly.min() < -1.0
