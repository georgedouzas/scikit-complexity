"""
# Friedmann expansion

A flat universe of matter and dark energy expands ever faster: matter brakes the expansion while the universe is
small, and once it has grown enough the cosmological constant takes over and the expansion accelerates towards an
exponential.
"""

# %%
# The run starts in the past, at the scale factor `a = 0.3`, with today's mixture `Ω_m = 0.3` and `Ω_Λ = 0.7` and
# `H0 = 1`. The factory sets the initial rate `a'` from the Friedmann equation. The default blueprint shows `a` and
# `a'`: the rate first falls while matter dominates and then rises.

import math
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
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class ScaleFactorElement(Element):
    """Homogeneous universe whose size is the scale factor `a`.

    The expansion rate is the derivative `a'`.

    Args:
        label:
            The label of the universe.

        a:
            The initial scale factor.

        values:
            Further values by name, such as the initial expansion rate `a'`, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[float, RealSet.open(0, oo)] = 1.0,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.a = a


class FriedmannAccelerationInteraction(Interaction):
    """Acceleration of the scale factor of a universe of matter and dark energy.

    The scale factor `a` of the target follows `a'' = -Ω_m H0² / (2 a²) + Ω_Λ H0² a`, the force of the potential
    `-Ω_m H0² / (2 a) - Ω_Λ H0² a² / 2`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the universe.

        H0:
            The Hubble constant.

        omega_matter:
            The density parameter of matter.

        omega_lambda:
            The density parameter of dark energy.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        H0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        omega_matter: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        omega_lambda: float = 0.7,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.H0 = H0
        self.omega_matter = omega_matter
        self.omega_lambda = omega_lambda

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the scale factor.

        Args:
            context:
                The namespace of the universe, the time `t`, and the parameters.
        """
        super()._prepare(context)
        a = context.target.a
        acceleration = -context.omega_matter * context.H0**2 / (2 * a**2) + context.omega_lambda * context.H0**2 * a
        self.laws_ = [RateLaw(a.diff(context.t, 2), acceleration)]


class FriedmannExpansionSystem(BaseSystem):
    """The scale factor of a homogeneous universe of matter and dark energy.

    The system follows Friedmann and Lemaître.

    The acceleration equation `a² a'' = -4 pi G M / 3 + Lambda a³ / 3` is written with the density parameters of matter
    `Ω_m = 8 pi G M / (3 H0²)` and of the cosmological constant `Ω_Λ = Lambda / (3 H0²)` in units of the Hubble constant
    `H0` at `a = 1`, so `a² a'' = -Ω_m H0² / 2 + Ω_Λ H0² a³`. The initial expansion rate follows from the Friedmann
    equation `a'² = H0² (Ω_m / a + Ω_Λ a² + 1 - Ω_m - Ω_Λ)`, which stays a first integral of the motion. Matter
    decelerates the expansion and dark energy accelerates it once `a` exceeds `(Ω_m / (2 Ω_Λ))^(1/3)`. The system has
    the scale factor `universe.a` and its rate `universe.a'`.

    Args:
        a:
            The initial scale factor.

        H0:
            The Hubble constant, the expansion rate at `a = 1`.

        omega_matter:
            The density parameter of matter.

        omega_lambda:
            The density parameter of the cosmological constant.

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

    Raises:
        ValidationError:
            The universe does not expand at the initial scale factor.

    References:
        - Friedmann 1922
        - Lemaître 1927
        - Satz 2022
    """

    _topics = ('cosmology', 'ode', 'second order', 'gravity', 'dark energy')

    def __init__(
        self,
        *,
        a: float = 1.0,
        H0: float = 1.0,
        omega_matter: float = 0.3,
        omega_lambda: float = 0.7,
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
        self.a = a
        self.H0 = H0
        self.omega_matter = omega_matter
        self.omega_lambda = omega_lambda

    def _get_square(self) -> float:
        """Return the squared expansion rate that the Friedmann equation gives at the starting scale factor."""
        return self.H0**2 * (
            self.omega_matter / self.a + self.omega_lambda * self.a**2 + 1 - self.omega_matter - self.omega_lambda
        )

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The scale factor and the density parameters give a negative squared expansion rate, named in the
                message.
        """
        super()._check()
        square = self._get_square()
        if square < 0:
            error_msg = (
                f'The a, omega_matter, and omega_lambda of {self._get_owner()} give a negative squared expansion rate '
                f'{square} at a = {self.a}. Choose a, omega_matter, and omega_lambda for which it is positive.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the scale factor of a homogeneous universe of matter and dark energy."""
        universe = ScaleFactorElement('universe', a=self.a, values={"a'": math.sqrt(self._get_square())})
        acceleration = FriedmannAccelerationInteraction(
            'acceleration',
            target='universe',
            H0=self.H0,
            omega_matter=self.omega_matter,
            omega_lambda=self.omega_lambda,
        )
        return System(self.label, elements=[universe], interactions=[acceleration])


SYSTEM = 'friedmann_expansion'

system = FriedmannExpansionSystem(a=0.3, H0=1.0, omega_matter=0.3, omega_lambda=0.7)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 0.01, observers=[observer])

# %%
# Exact solution
# --------------
# The flat universe of matter and a cosmological constant has the exact scale factor
# `a(τ) = (Ω_m / Ω_Λ)^(1/3) sinh^(2/3)(3 sqrt(Ω_Λ) H0 τ / 2)`, with `τ` the time since the big bang. The simulated
# scale factor should lie on it, and the deceleration should turn into acceleration at `a = (Ω_m / (2 Ω_Λ))^(1/3)`.

matter, vacuum = 0.3, 0.7


def exact(age):
    """Return the scale factor of the flat matter and vacuum universe at an age."""
    return (matter / vacuum) ** (1 / 3) * np.sinh(1.5 * np.sqrt(vacuum) * age) ** (2 / 3)


start = 2 / (3 * np.sqrt(vacuum)) * np.arcsinh(np.sqrt(vacuum / matter * 0.3**3))
times = np.asarray(trajectory.times)
scale = np.ravel(trajectory.get_values('universe.a'))
rate = np.ravel(trajectory.get_values("universe.a'"))
fig, (growth, speed) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(times, scale, label='simulated')
growth.plot(times, exact(start + times), '--', color='black', label='exact')
growth.set_xlabel('time')
growth.set_ylabel('scale factor a')
growth.set_title('Scale factor against the exact solution')
growth.legend()
speed.plot(scale, rate)
speed.axvline((matter / (2 * vacuum)) ** (1 / 3), linestyle='--', color='grey', label='start of acceleration')
speed.set_xlabel('scale factor a')
speed.set_ylabel("expansion rate a'")
speed.set_title('Deceleration, then acceleration')
speed.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. A flat universe of matter grows as `(1 + 3 H0 t / 2)^(2/3)`,
# and a universe with dark energy keeps the Friedmann equation as a first integral and accelerates.


def _run(system, until, dt):
    """Return an accurate run of a system from 0 to a time every `dt`."""
    horizon = np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)
    accurate = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)
    return system.set_params(solver=accurate).prepare().simulate(horizon=horizon)


check_system(FriedmannExpansionSystem(a=0.3, H0=1.0, omega_matter=0.3, omega_lambda=0.7))
run = _run(FriedmannExpansionSystem(omega_matter=1.0, omega_lambda=0.0), 3.0, 0.1)
expected = (1 + 1.5 * np.asarray(run.times)) ** (2 / 3)
np.testing.assert_allclose(np.ravel(run.get_values('universe.a')), expected, rtol=1e-8)
run = _run(FriedmannExpansionSystem(), 2.0, 0.05)
a, rate = (np.ravel(run.get_values(name)) for name in ('universe.a', "universe.a'"))
friedmann = rate**2 - (0.3 / a + 0.7 * a**2)
assert np.abs(friedmann).max() < 1e-8
assert np.all(np.diff(rate) > 0)
