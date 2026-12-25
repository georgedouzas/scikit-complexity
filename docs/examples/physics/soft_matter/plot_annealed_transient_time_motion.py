"""
# Annealed transient time motion

Every walker diffuses with its own coefficient and draws a new one at random times. Slow walkers keep their small
coefficients for long, so the dark slow walkers stay near the origin while the bright fast ones spread out.
"""

# %%
# The example builds `AnnealedTransientTimeMotionSystem` with 500 walkers in the plane, whose diffusion coefficients `D`
# have the density `D^(-1/2) / 2` on `(0, 1)` and last for exponential times of mean `1 / D`, and simulates it to time
# 500. Noise laws move the walkers, and the solver stops every walker at its own changes of coefficient. The observer
# saves every frame with the default blueprint, whose primary view shows the walkers colored by their coefficients.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, JumpLaw, NoiseLaw
from skcomplex.components.laws.utils import draw
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role, check_random_state

ANNEALED_TRANSIENT_TIME_MOTION_SOLVER = SDESolver(dt=0.5)


class TransientWalkerElement(Element):
    """Brownian walkers at the positions `x` with the diffusion coefficients `D`.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one row per walker or shared.

        D:
            The initial diffusion coefficient, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.
    """

    def __init__(self, label: str, *, x: object = (0.0, 0.0), D: object = 0.5, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.D = D


class TransientDiffusionInteraction(Interaction):
    """Brownian motion whose diffusion coefficient `D` is redrawn at random times.

    The position `x` diffuses with `D`, and after an exponential waiting time of mean `D^(-gamma)` the coefficient is
    redrawn from the density `sigma D^(sigma - 1)` on `(0, 1)`, the beta distribution `B(sigma, 1)`, so slow walkers
    wait long before they change. It is a protein that binds and unbinds in a cell membrane, or a tracer in a
    heterogeneous gel.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

        sigma:
            The exponent of the density of diffusion coefficients near zero.

        gamma:
            The exponent of the mean waiting time `D^(-gamma)`.
    """

    _law_classes = (NoiseLaw, JumpLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        sigma: Annotated[float, RealSet.open(0, oo)] = 0.5,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.sigma = sigma
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the positions of the target and the changes of their diffusion coefficients.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x, D = s.target.x, s.target.D
        waiting = draw('wait', 'expon', scale=D ** (-s.gamma))
        reset = {D: draw('coefficient', 'beta', a=s.sigma, b=1)}
        self.laws_ = [
            DynamicLaw(target=x, noise=sqrt(2 * D)),
            DynamicLaw(jumps={self.label: {'waiting': waiting, 'reset': reset}}),
        ]


class AnnealedTransientTimeMotionSystem(BaseSystem):
    """Annealed transient time motion.

    The diffusion coefficient of Brownian walkers changes at random times.

    Every walker diffuses with a coefficient `D` of density `sigma D^(sigma - 1)` on `(0, 1)` and keeps it for an
    exponential time of mean `D^(-gamma)`, so slow walkers stay slow for long. For `sigma < gamma` the ensemble mean
    squared displacement grows as `t^(sigma / gamma)`. The system has the positions `walkers.x`, the coefficients
    `walkers.D`, and the change count `changes.renewals`.

    Args:
        n_walkers:
            The number of independent walkers.

        sigma:
            The exponent of the density of diffusion coefficients near zero.

        gamma:
            The exponent of the mean waiting time `D^(-gamma)`.

        n_dim:
            The number of dimensions.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the first diffusion coefficients.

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
        - Massignan et al. 2014
    """

    _topics = ('anomalous diffusion', 'renewal process', 'heterogeneity', 'sde')

    def __init__(
        self,
        *,
        n_walkers: int = 500,
        sigma: float = 0.5,
        gamma: float = 1.0,
        n_dim: int = 2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ANNEALED_TRANSIENT_TIME_MOTION_SOLVER,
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
        self.sigma = sigma
        self.gamma = gamma
        self.n_dim = n_dim

    def _build_system(self) -> System:
        """Return the system of walkers whose diffusion coefficient changes at random times."""
        coefficients = check_random_state(self.random_state).beta(self.sigma, 1.0, self.n_walkers)
        walkers = TransientWalkerElement(
            'walkers',
            x=np.zeros((self.n_walkers, self.n_dim)),
            D=coefficients,
            n_members=self.n_walkers,
        )
        changes = TransientDiffusionInteraction('changes', target='walkers', sigma=self.sigma, gamma=self.gamma)
        return System(
            self.label,
            elements=[walkers],
            interactions=[changes],
            space=ContinuousSpace(n_dim=self.n_dim),
        )


SYSTEM = 'annealed_transient_time_motion'

system = AnnealedTransientTimeMotionSystem(n_walkers=500, sigma=0.5, gamma=1.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.5)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(201) * 2.5, observers=[observer])

# %%
# Subdiffusion from heterogeneous diffusion
# -----------------------------------------
# Massignan et al. (2014) show that the ensemble mean squared displacement grows as `t^(sigma / gamma)` for
# `sigma < gamma`, here `t^0.5`, although every walker diffuses normally between changes. The curve should approach the
# dashed line of slope 0.5 at long times. The coefficients the walkers hold at a time are biased towards small values,
# since small coefficients last longer.

times = trajectory.times[1:]
squared = np.mean(np.sum(trajectory.get_values('walkers.x')[1:] ** 2, axis=-1), axis=1)
late = times > 50
slope = np.polyfit(np.log(times[late]), np.log(squared[late]), 1)[0]
fig, (displacement, coefficients) = plt.subplots(1, 2, figsize=(10, 4))
displacement.loglog(times, squared, label=f'trajectory, slope {slope:.2f} after t = 50')
displacement.loglog(times, squared[-1] * (times / times[-1]) ** 0.5, '--', color='black', label='slope 0.5')
displacement.set_xlabel('time t')
displacement.set_ylabel('ensemble mean squared displacement')
displacement.set_title('Subdiffusion, <x^2> ~ t^(sigma / gamma)')
displacement.legend()
coefficients.hist(trajectory.get_values('walkers.D')[0], bins=20, alpha=0.6, label='at t = 0, drawn from B(1/2, 1)')
coefficients.hist(trajectory.get_values('walkers.D')[-1], bins=20, alpha=0.6, label='at t = 500')
coefficients.set_xlabel('diffusion coefficient D')
coefficients.set_ylabel('number of walkers')
coefficients.set_title('Small coefficients last longer')
coefficients.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the walkers spread as `t^(sigma / gamma)` at long times.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(AnnealedTransientTimeMotionSystem(n_walkers=500, sigma=0.5, gamma=1.0, random_state=0))


def _exponent(trajectory, name, start):
    """Return the scaling exponent of the ensemble mean squared displacement after a time."""
    times = trajectory.times
    squared = np.mean(np.sum(trajectory.get_values(name) ** 2, axis=-1), axis=1)
    late = times > start
    return np.polyfit(np.log(times[late]), np.log(squared[late]), 1)[0]


# Check that 10000 walkers with sigma 0.5 and gamma 1 spread as t^(sigma / gamma) at long times.
system = AnnealedTransientTimeMotionSystem(n_walkers=10000, sigma=0.5, gamma=1.0, n_dim=1, random_state=0)
system.set_params(solver=SDESolver(dt=1.0))
trajectory = system.prepare().simulate(horizon=_horizon(2000, 20))
np.testing.assert_allclose(_exponent(trajectory, 'walkers.x', 100), 0.5, rtol=0, atol=0.1)
