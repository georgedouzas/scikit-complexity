"""
# Saltzman-Maasch glacial cycles

Ice volume, carbon dioxide, and the deep ocean temperature drive each other around a self-sustained cycle of about
100 kyr, without any orbital forcing: the ice builds up while carbon dioxide falls, then retreats as it rises.
"""

# %%
# The example builds `SaltzmanGlaciationSystem` with the default constants and no forcing, and runs for 50 time units
# of 10 kyr, half a million years. The default blueprint shows the three anomalies in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, pi

from shared.checks import check_system
from skcomplex.analysis import spectrum
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class SaltzmanMaaschElement(Element):
    """Climate of the Saltzman-Maasch glacial cycles.

    The climate holds the anomalies of global ice volume `x`, atmospheric carbon dioxide `y`, and deep ocean
    temperature `z`.

    Args:
        label:
            The label of the climate.

        x:
            The initial ice volume anomaly.

        y:
            The initial carbon dioxide anomaly.

        z:
            The initial deep ocean temperature anomaly.
    """

    def __init__(self, label: str, *, x: float = -0.2, y: float = 1.0, z: float = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class SaltzmanMaaschInteraction(Interaction):
    """Feedbacks of ice volume, carbon dioxide, and deep ocean temperature, with the orbital forcing.

    The anomalies of the target follow `dx/dt = -x - y - u z - nu F(t)`, `dy/dt = -p z + r y - s y^2 - y^3`, and
    `dz/dt = -q (x + z)`, where `F(t) = cos(2π t0 t / 22.1) - cos(2π t0 t / 44.1)` is the orbital forcing of
    precession and obliquity.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the climate.

        p:
            The effect of the deep ocean temperature on carbon dioxide.

        q:
            The relaxation rate of the deep ocean temperature to the ice volume.

        r:
            The growth rate of carbon dioxide by its own feedback.

        s:
            The quadratic saturation of carbon dioxide.

        u:
            The effect of the deep ocean temperature on ice volume.

        nu:
            The amplitude of the orbital forcing.

        t0:
            The time unit in thousands of years, which scales the orbital periods.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        p: float = 1.0,
        q: float = 2.5,
        r: float = 1.3,
        s: float = 0.6,
        u: float = 0.2,
        nu: float = 0.0,
        t0: float = 10.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.p = p
        self.q = q
        self.r = r
        self.s = s
        self.u = u
        self.nu = nu
        self.t0 = t0

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three anomalies.

        Args:
            context:
                The namespace of the climate, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, y, z, t = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
            context.get_value('time'),
        )
        forcing = cos(2 * pi * context.get_value('t0') * t / 22.1) - cos(2 * pi * context.get_value('t0') * t / 44.1)
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=-x - y - context.get_value('u') * z - context.get_value('nu') * forcing),
            DynamicLaw(
                target=y.diff(t),
                rate=-context.get_value('p') * z + context.get_value('r') * y - context.get_value('s') * y**2 - y**3,
            ),
            DynamicLaw(target=z.diff(t), rate=-context.get_value('q') * (x + z)),
        ]


class SaltzmanGlaciationSystem(BaseSystem):
    """The glacial cycles of Saltzman and Maasch.

    The cycles are a self-sustained oscillation of ice, carbon, and ocean.

    The anomalies of global ice volume `x`, atmospheric carbon dioxide `y`, and deep ocean temperature `z` follow `dx/dt
    = -x - y - u z - nu F(t)`, `dy/dt = -p z + r y - s y^2 - y^3`, and `dz/dt = -q (x + z)`. The time unit is 10 kyr,
    and `F(t) = cos(2π t / 2.21) - cos(2π t / 4.41)` is a quasiperiodic orbital forcing with the periods of precession
    and obliquity. Without forcing the default constants give a limit cycle of about 100 kyr. The system has the
    anomalies `climate.x`, `climate.y`, and `climate.z`.

    Args:
        x:
            The initial ice volume anomaly.

        y:
            The initial carbon dioxide anomaly.

        z:
            The initial deep ocean temperature anomaly.

        p:
            The effect of the deep ocean temperature on carbon dioxide.

        q:
            The relaxation rate of the deep ocean temperature to the ice volume.

        r:
            The growth rate of carbon dioxide by its own feedback.

        s:
            The quadratic saturation of carbon dioxide.

        u:
            The effect of the deep ocean temperature on ice volume.

        nu:
            The amplitude of the orbital forcing.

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
        - Saltzman and Maasch 1991
        - Datseris and Parlitz 2022
    """

    _topics = ('ode', 'limit cycle', 'ice ages', 'paleoclimate')

    def __init__(
        self,
        *,
        x: float = -0.2,
        y: float = 1.0,
        z: float = 0.0,
        p: float = 1.0,
        q: float = 2.5,
        r: float = 1.3,
        s: float = 0.6,
        u: float = 0.2,
        nu: float = 0.0,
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
        self.y = y
        self.z = z
        self.p = p
        self.q = q
        self.r = r
        self.s = s
        self.u = u
        self.nu = nu

    def _build_system(self) -> System:
        """Return the system of the climate and its feedbacks."""
        feedbacks = SaltzmanMaaschInteraction(
            'feedbacks',
            target='climate',
            p=self.p,
            q=self.q,
            r=self.r,
            s=self.s,
            u=self.u,
            nu=self.nu,
        )
        return System(
            self.label,
            components=[SaltzmanMaaschElement('climate', x=self.x, y=self.y, z=self.z), feedbacks],
        )


SYSTEM = 'saltzman_glaciation'

system = SaltzmanGlaciationSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(1001) * 0.05, observers=[observer])

# %%
# The 100 kyr cycle
# -----------------
# On the limit cycle ice volume and carbon dioxide should trace one closed loop, and the power spectrum of a long run of
# ice volume should peak at a period near 100 kyr.

run = SaltzmanGlaciationSystem().prepare().simulate(horizon=np.arange(8001) * 0.05)
settled = run.times > 20
ice, carbon = run.get_values('climate.x')[settled], run.get_values('climate.y')[settled]
power = spectrum(ice, kind_params={'dt': 0.05})
frequencies, density = power.frequencies, power.power[0]
peak = frequencies[1:][np.argmax(density[1:])]
fig, (loop, spectrum_axes) = plt.subplots(1, 2, figsize=(10, 4))
loop.plot(ice, carbon)
loop.set_xlabel('ice volume x')
loop.set_ylabel('carbon dioxide y')
loop.set_title('One closed loop')
spectrum_axes.semilogy(10 / frequencies[1:], density[1:])
spectrum_axes.axvline(10 / peak, color='black', linestyle='--', label=f'period {10 / peak:.0f} kyr')
spectrum_axes.set_xscale('log')
spectrum_axes.set_xlabel('period (kyr)')
spectrum_axes.set_ylabel('power spectral density')
spectrum_axes.set_title('Power spectrum of ice volume')
spectrum_axes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the unforced glacial system oscillates with a period
# of about 100 kyr.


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


check_system(SaltzmanGlaciationSystem())
glacial = _run_default(SaltzmanGlaciationSystem(), until=50.0, dt=0.05)
ice = glacial.get_values('climate.x')
rising = glacial.times[1:][(ice[:-1] < 0) & (ice[1:] >= 0)]
periods = np.diff(rising[rising > 10.0])
assert len(periods) >= 2
assert np.allclose(periods, 10.6, atol=0.5)
