"""
# Landau relaxation

In Landau's theory the order parameter of a magnet slides down the free energy
`F = a (T - Tc) phi^2 / 2 + b phi^4 / 4`. Below the critical temperature the free energy has two minima at
`phi = +-sqrt(a (Tc - T) / b)` and a small initial magnetization grows to one of them. Above it the only minimum is
zero. The view shows the order parameter at `T = 0.5 Tc` growing from 0.1 along an S-shaped curve to `sqrt(0.5)`.
"""

# %%
# The example builds `LandauRelaxationSystem` with `a = b = Gamma = 1` and `Tc = 1`. The observer saves every frame
# of 0.1 with the default blueprint, whose primary view is the time series of the order parameter.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class LandauRelaxationInteraction(Interaction):
    """Relaxation of an order parameter down the gradient of the Landau free energy.

    The order parameter follows `phi' = -Gamma (a (T - Tc) phi + b phi^3 - h)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the magnet, whose value `phi` is the order parameter.

        temperature:
            The temperature.

        Tc:
            The critical temperature.

        a:
            The coefficient of the quadratic term per unit temperature.

        b:
            The coefficient of the quartic term.

        h:
            The external field.

        Gamma:
            The kinetic coefficient.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        temperature: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        Tc: Annotated[float, RealSet.open(0, oo)] = 1.0,
        a: Annotated[float, RealSet.open(0, oo)] = 1.0,
        b: Annotated[float, RealSet.open(0, oo)] = 1.0,
        h: float = 0.0,
        Gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.temperature = temperature
        self.Tc = Tc
        self.a = a
        self.b = b
        self.h = h
        self.Gamma = Gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the relaxation of the order parameter of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, phi = context, context.target.phi
        force = s.a * (s.temperature - s.Tc) * phi + s.b * phi**3 - s.h
        self.laws_ = [RateLaw(phi.diff(s.t), -s.Gamma * force)]


class LandauRelaxationSystem(BaseSystem):
    """The relaxation of a Landau order parameter.

    The order parameter relaxes to `sqrt(a (Tc - T) / b)` below `Tc` and to 0 above it.

    The relaxation time `1 / (Gamma a |T - Tc|)` diverges at the critical temperature, which is critical slowing down.
    The system has the order parameter `magnet.phi`.

    Args:
        phi:
            The initial order parameter.

        temperature:
            The temperature.

        Tc:
            The critical temperature.

        a:
            The coefficient of the quadratic term per unit temperature.

        b:
            The coefficient of the quartic term.

        h:
            The external field.

        Gamma:
            The kinetic coefficient.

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
        - Landau 1937
        - Gros 2015
    """

    _topics = ('ode', 'mean field', 'phase transition', 'critical slowing down')

    def __init__(
        self,
        *,
        phi: float = 0.1,
        temperature: float = 0.5,
        Tc: float = 1.0,
        a: float = 1.0,
        b: float = 1.0,
        h: float = 0.0,
        Gamma: float = 1.0,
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
        self.phi = phi
        self.temperature = temperature
        self.Tc = Tc
        self.a = a
        self.b = b
        self.h = h
        self.Gamma = Gamma

    def _build_system(self) -> System:
        """Return the magnet and the relaxation of its order parameter."""
        relaxation = LandauRelaxationInteraction(
            'relaxation',
            target='magnet',
            temperature=self.temperature,
            Tc=self.Tc,
            a=self.a,
            b=self.b,
            h=self.h,
            Gamma=self.Gamma,
        )
        return System(
            self.label,
            elements=[Element('magnet', values={'phi': self.phi})],
            interactions=[relaxation],
        )


SYSTEM = 'landau_relaxation'

system = LandauRelaxationSystem(temperature=0.5)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# Critical slowing down
# ---------------------
# Linearizing the relaxation about the minimum gives an exponential approach with the time `1 / (a (T - Tc))` above
# `Tc` and `1 / (2 a (Tc - T))` below it, both diverging at `Tc`. The relaxation time measured from the late decay of
# `|phi - phi_min|` should follow these two branches on either side of the critical temperature.


def relaxation_time(temperature):
    """Return the relaxation time from the late exponential decay of the distance to the minimum."""
    until = 10 / abs(temperature - 1)
    run = (
        LandauRelaxationSystem(temperature=temperature)
        .prepare()
        .simulate(horizon=np.arange(0.0, until + until / 400 / 2, until / 400))
    )
    phi = run.get_values('magnet.phi')
    target = np.sqrt(max(1 - temperature, 0))
    distance = np.abs(phi - target)
    late = slice(120, 240)
    slope = np.polyfit(run.times[late], np.log(distance[late]), 1)[0]
    return -1 / slope


temperatures = np.concatenate([np.linspace(0.5, 0.95, 8), np.linspace(1.05, 1.5, 8)])
times = [relaxation_time(temperature) for temperature in temperatures]
below = np.linspace(0.5, 0.97, 100)
above = np.linspace(1.03, 1.5, 100)
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(temperatures, times, 'o', label='simulation')
ax.semilogy(below, 1 / (2 * (1 - below)), color='black', label='1 / (2 a (Tc - T))')
ax.semilogy(above, 1 / (above - 1), color='gray', label='1 / (a (T - Tc))')
ax.axvline(1.0, color='lightgray', linestyle='--')
ax.set_xlabel('temperature T / Tc')
ax.set_ylabel('relaxation time')
ax.set_title('The relaxation time diverges at the critical temperature')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the order parameter relaxes to `sqrt(a (Tc - T) / b)`
# below `Tc` and to 0 above it.

check_system(LandauRelaxationSystem(temperature=0.5))
for temperature, order in [(0.5, np.sqrt(0.5)), (2.0, 0.0)]:
    run = LandauRelaxationSystem(temperature=temperature).prepare().simulate(horizon=50)
    assert abs(run.get_values('magnet.phi')[-1] - order) <= 1e-6
