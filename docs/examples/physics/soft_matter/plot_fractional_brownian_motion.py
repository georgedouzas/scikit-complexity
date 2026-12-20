"""
# Fractional Brownian motion

The walkers are driven by noise whose increments anticorrelate over the whole run: a step to one side makes a step back
more likely, so the cloud spreads slower than Brownian motion and every path looks rougher.
"""

# %%
# The example builds `FractionalBrownianMotionSystem` with 500 walkers in the plane and the Hurst index `H = 0.3`, and
# simulates it to time 10. The fractional Euler-Maruyama stepper draws the correlated increments of the whole run on its
# grid before the first step. The observer saves every frame with the default blueprint, whose primary view shows the
# walkers.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.analysis import scaling
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import NoiseLaw
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, FractionalEulerMaruyamaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

FRACTIONAL_BROWNIAN_MOTION_SOLVER = FractionalEulerMaruyamaSolver(dt=0.01)


class FractionalWalkerElement(Element):
    """Walkers at the positions `x`, driven by fractional Brownian motion.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one row per walker or shared.

        n_members:
            The number of walkers, or `None` for one.
    """

    def __init__(self, label: str, *, x: object = (0.0, 0.0), n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class FractionalNoiseInteraction(Interaction):
    """Fractional Brownian noise, `dx = sqrt(2 D) dB_H`, whose increments are correlated in time.

    The increments of the position `x` anticorrelate for a Hurst index `H < 1/2` and correlate for `H > 1/2`. It is a
    monomer of a long polymer, a tracer in a viscoelastic gel, or the level of a river over the years.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

        D:
            The diffusion coefficient.

        H:
            The Hurst index of the driving fractional Brownian motion.
    """

    _law_classes = (NoiseLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D: Annotated[float, RealSet.open(0, oo)] = 1.0,
        H: Annotated[float, RealSet.open(0, 1)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D = D
        self.H = H

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fractional noise of the positions of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [NoiseLaw(context.target.x, sqrt(2 * context.D), hurst=context.H)]


class FractionalBrownianMotionSystem(BaseSystem):
    """Fractional Brownian motion, `dx = sqrt(2 D) dB_H`.

    Along every axis `<x^2> = 2 D t^(2 H)`.

    The increments are correlated over the whole run: they anticorrelate for `H < 1/2`, which makes the walkers
    subdiffusive, and correlate for `H > 1/2`, which makes them superdiffusive. The system has the positions
    `walkers.x`.

    Args:
        n_walkers:
            The number of independent walkers.

        H:
            The Hurst index.

        D:
            The diffusion coefficient.

        n_dim:
            The number of dimensions.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Mandelbrot and Van Ness 1968
    """

    _topics = ('anomalous diffusion', 'fractional noise', 'long memory', 'sde')

    def __init__(
        self,
        *,
        n_walkers: int = 500,
        H: float = 0.3,
        D: float = 1.0,
        n_dim: int = 2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FRACTIONAL_BROWNIAN_MOTION_SOLVER,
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
        self.H = H
        self.D = D
        self.n_dim = n_dim

    def _build_system(self) -> System:
        """Return the system of walkers driven by fractional Brownian motion."""
        walkers = FractionalWalkerElement('walkers', x=np.zeros((self.n_walkers, self.n_dim)), n_members=self.n_walkers)
        return System(
            self.label,
            elements=[walkers],
            interactions=[FractionalNoiseInteraction('noise', target='walkers', D=self.D, H=self.H)],
            space=ContinuousSpace(n_dim=self.n_dim),
        )


SYSTEM = 'fractional_brownian_motion'

system = FractionalBrownianMotionSystem(n_walkers=500, H=0.3, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = FractionalEulerMaruyamaSolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(201) * 0.05, observers=[observer])

# %%
# Scaling and memory
# ------------------
# Fractional Brownian motion has `<x^2> = 2 D t^(2 H)` along every axis, so the ensemble mean squared displacement in
# the plane should follow the dashed line `4 D t^0.6`. Detrended fluctuation analysis of the increments of each walker
# should give Hurst exponents spread around `H = 0.3`, below the 0.5 of independent increments.

times = trajectory.times[1:]
positions = trajectory.get_values('walkers.x')
squared = np.mean(np.sum(positions[1:] ** 2, axis=-1), axis=1)
exponents = scaling(np.diff(positions[:, :100, 0], axis=0)).exponent
fig, (displacement, memory) = plt.subplots(1, 2, figsize=(10, 4))
displacement.loglog(times, squared, label='trajectory')
displacement.loglog(times, 4 * times**0.6, '--', color='black', label='4 D t^(2 H)')
displacement.set_xlabel('time t')
displacement.set_ylabel('ensemble mean squared displacement')
displacement.set_title('Subdiffusion, <x^2> ~ t^(2 H)')
displacement.legend()
memory.hist(exponents, bins=15)
memory.axvline(0.3, color='black', linestyle='--', label='H = 0.3')
memory.axvline(0.5, color='gray', linestyle=':', label='independent increments')
memory.set_xlabel('Hurst exponent by detrended fluctuation analysis')
memory.set_ylabel('number of walkers')
memory.set_title(f'Anticorrelated increments, mean {np.mean(exponents):.2f}')
memory.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the walkers spread as `t^(2 H)` with increments of Hurst
# exponent `H`.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(FractionalBrownianMotionSystem(n_walkers=500, H=0.3, random_state=0))


def _exponent(trajectory, name, start):
    """Return the scaling exponent of the ensemble mean squared displacement after a time."""
    times = trajectory.times
    squared = np.mean(np.sum(trajectory.get_values(name) ** 2, axis=-1), axis=1)
    late = times > start
    return np.polyfit(np.log(times[late]), np.log(squared[late]), 1)[0]


# Check that 1000 walkers with H = 0.3 spread as t^0.6, with increments of Hurst exponent 0.3.
system = FractionalBrownianMotionSystem(
    n_walkers=1000,
    H=0.3,
    n_dim=1,
    solver=FractionalEulerMaruyamaSolver(dt=0.01),
    random_state=0,
)
simulation = system.prepare().simulate(horizon=_horizon(10, 0.01))
trajectory = simulation
np.testing.assert_allclose(_exponent(trajectory, 'walkers.x', 0.05), 0.6, rtol=0, atol=0.05)
steps = np.diff(trajectory.get_values('walkers.x')[:, :100, 0], axis=0)
exponents = scaling(steps).exponent
np.testing.assert_allclose(np.mean(exponents), 0.3, rtol=0, atol=0.05)
