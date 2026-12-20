"""
# Exponential-linear growth

The tumour volume first grows exponentially, then bends into a straight line once its growth reaches the limiting rate
of 67.8 mm³ a day, near day 15.
"""

# %%
# The example builds `ExponentialLinearGrowthSystem` and runs it for 40 days from 2 mm³ with the breast cancer fit of
# Padmanabhan et al. The observer saves every frame with the default blueprint, whose primary view is the time series of
# the volume.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import minimum
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class ExponentialLinearGrowthInteraction(Interaction):
    """Growth that is exponential until it reaches a linear rate, and linear after.

    The exponential growth is `dx/dt = r0 x`, and the linear rate is `r`.

    The switch happens at `tau = log(r / (r0 n0)) / r0`, where the two rates meet, so the solution is continuously
    differentiable.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the tumour.

        r0:
            The exponential growth rate.

        r:
            The linear growth rate.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r0: Annotated[float, RealSet.open(0, oo)] = 0.31,
        r: Annotated[float, RealSet.open(0, oo)] = 67.8,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r0 = r0
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the `x` of the target.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [RateLaw(context.target.x, self._get_rate(context))]

    def _get_rate(self, s: SimpleNamespace) -> Expression:
        """Return the rate `min(r0 x, r)`.

        Args:
            s:
                The namespace of the symbols the laws can use.

        Returns:
            rate:
                The rate of the size of the tumour.
        """
        exponential = s.r0 * s.target.x
        return minimum(exponential, s.r)


class ExponentialLinearGrowthSystem(BaseSystem):
    """A tumour that grows exponentially while small and linearly later.

    The growth turns linear once it reaches a limiting rate.

    The defaults are the fit to breast cancer volumes in mm³ and days, which switches near day 15. The system has the
    volume `tumour.x`.

    Args:
        n:
            The initial volume.

        r0:
            The exponential growth rate.

        r:
            The linear growth rate.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Benzekry et al. 2014
    """

    _topics = ('tumour growth', 'ode', 'piecewise')

    def __init__(
        self,
        *,
        n: float = 2.0,
        r0: float = 0.31,
        r: float = 67.8,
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
        self.n = n
        self.r0 = r0
        self.r = r

    def _build_system(self) -> System:
        """Return the system of a tumour."""
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n)],
            interactions=[ExponentialLinearGrowthInteraction('growth', target='tumour', r0=self.r0, r=self.r)],
        )


SYSTEM = 'exponential_linear_growth'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ExponentialLinearGrowthSystem(n=2.0).prepare().simulate(horizon=np.arange(201) * 0.2, observers=[observer])

# %%
# Growth rate
# -----------
# The growth rate `dn/dt` should rise in proportion to the volume, as `r0 n`, until it reaches `r` at
# `tau = log(r / (r0 n0)) / r0`, and stay constant after.

times, volume = trajectory.times, trajectory.get_values('tumour.x')
r0, r = 0.31, 67.8
tau = np.log(r / (r0 * 2.0)) / r0
fig, (curve, rate) = plt.subplots(1, 2, figsize=(10, 4))
curve.semilogy(times, volume)
curve.axvline(tau, color='grey', linestyle=':', label='switch at tau')
curve.set_xlabel('time (days)')
curve.set_ylabel('volume (mm³)')
curve.set_title('Straight on a log scale until tau')
curve.legend()
rate.plot(times, np.gradient(volume, times), label='simulated')
rate.plot(times, np.minimum(r0 * volume, r), '--', color='black', label='min(r0 n, r)')
rate.set_xlabel('time (days)')
rate.set_ylabel('growth rate (mm³ / day)')
rate.set_title('The growth rate saturates at r')
rate.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The tumour grows exponentially until `r0 n` reaches `r`, at
# `tau`, and linearly at rate `r` after.

check_system(ExponentialLinearGrowthSystem(n=2.0))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


run = _run_precise(ExponentialLinearGrowthSystem(n=2.0, r0=0.31, r=67.8), until=40.0, dt=0.5)
times, n = run.times, run.get_values('tumour.x')
tau = np.log(67.8 / (0.31 * 2.0)) / 0.31
early = times <= tau
assert np.allclose(n[early], 2.0 * np.exp(0.31 * times[early]), rtol=1e-6)
assert np.allclose(n[~early], 67.8 / 0.31 + 67.8 * (times[~early] - tau), rtol=1e-6)
