"""
# Scaled Brownian motion

In scaled Brownian motion the diffusion coefficient decays in time as `t^(alpha - 1)`, as in a medium that cools or
stiffens. With `alpha = 0.5` the walkers move fast at first and then slow down, so their paths fan out quickly and then
wander with ever smaller steps, and the spread grows as `t^0.5` instead of `t`. The view shows the paths of eight
walkers.
"""

# %%
# The example builds `ScaledBrownianMotionSystem` with eight walkers, `alpha = 0.5`, `K = 1`, and `t0 = 0.01`. The
# Euler-Maruyama stepper takes steps of 0.01 and the observer saves every frame of 0.05 with the default blueprint,
# whose primary view is the time series of the positions.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

SDE_SOLVER = SDESolver(dt=0.01)


class ScaledWalkerElement(Element):
    """Walkers at the positions `x`.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.
    """

    def __init__(self, label: str, *, x: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x


class ScaledNoiseInteraction(Interaction):
    """Noise whose diffusion coefficient `K alpha (t + t0)^(alpha - 1)` changes in time.

    The position follows `dx = sqrt(2 K alpha (t + t0)^(alpha - 1)) dW`, Brownian motion on the rescaled clock
    `t^alpha`. It is a tracer in a cooling or ageing medium, or a walker whose steps shrink or grow in time.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

        K:
            The generalized diffusion coefficient.

        alpha:
            The anomalous diffusion exponent.

        t0:
            The time offset of the diffusion coefficient.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: Annotated[float, RealSet.open(0, oo)] = 1.0,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.5,
        t0: Annotated[float, RealSet.open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.K = K
        self.alpha = alpha
        self.t0 = t0

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the position of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.x'),
                noise=sqrt(
                    2
                    * s.get_value('K')
                    * s.get_value('alpha')
                    * (s.get_value('time') + s.get_value('t0')) ** (s.get_value('alpha') - 1),
                ),
            ),
        ]


class ScaledBrownianMotionSystem(BaseSystem):
    """Scaled Brownian motion, `dx = sqrt(2 K alpha (t + t0)^(alpha - 1)) dW`.

    Its mean squared displacement is `<x^2> ~ 2 K t^alpha`.

    The diffusion coefficient changes deterministically in time, which is the same as running Brownian motion on the
    rescaled clock `t^alpha`. The offset `t0` keeps the coefficient finite at the start. The system has the positions
    `walkers.x`.

    Args:
        n_particles:
            The number of independent walkers.

        alpha:
            The anomalous diffusion exponent, below 1 for subdiffusion and above 1 for superdiffusion.

        K:
            The generalized diffusion coefficient.

        t0:
            The time offset of the diffusion coefficient.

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
        - Lim and Muniandy 2002
        - Jeon et al. 2014
    """

    _topics = ('anomalous diffusion', 'sde', 'non-ergodic')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        alpha: float = 0.5,
        K: float = 1.0,
        t0: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.n_particles = n_particles
        self.alpha = alpha
        self.K = K
        self.t0 = t0

    def _build_system(self) -> System:
        """Return the system of walkers whose diffusion coefficient changes in time."""
        return System(
            self.label,
            components=[
                ScaledWalkerElement('walkers', n_members=self.n_particles),
                ScaledNoiseInteraction('noise', target='walkers', K=self.K, alpha=self.alpha, t0=self.t0),
            ],
        )


SYSTEM = 'scaled_brownian_motion'

system = ScaledBrownianMotionSystem(n_particles=8, alpha=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(201) * 0.05, observers=[observer])

# %%
# Anomalous mean squared displacement
# -----------------------------------
# Integrating the diffusion coefficient gives `<x^2> = 2 K ((t + t0)^alpha - t0^alpha)`, close to `2 K t^alpha`
# once `t >> t0`. The mean squared displacements of 2000 walkers should follow these laws for subdiffusion with
# `alpha = 0.5` and superdiffusion with `alpha = 1.5`, on either side of the normal diffusion `2 K t`.

fig, ax = plt.subplots(figsize=(7, 4))
for alpha, color in ((0.5, 'tab:blue'), (1.5, 'tab:orange')):
    walkers = ScaledBrownianMotionSystem(n_particles=2000, alpha=alpha, solver=solver, random_state=1).prepare()
    run = walkers.simulate(horizon=np.arange(201) * 0.05)
    times = run.times[1:]
    squared = np.mean(run.get_values('walkers.x')[1:] ** 2, axis=1)
    ax.loglog(times, squared, 'o', markersize=3, color=color, label=f'simulation, alpha = {alpha}')
    exact = 2 * ((times + 0.01) ** alpha - 0.01**alpha)
    ax.loglog(times, exact, color=color, label=f'2 K ((t + t0)^{alpha} - t0^{alpha})')
ax.loglog(times, 2 * times, ':', color='gray', label='normal diffusion, 2 K t')
ax.set_xlabel('time t')
ax.set_ylabel('mean squared displacement')
ax.set_title('Sub- and superdiffusion from a time-dependent diffusivity')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the mean squared displacement grows as `t^alpha`.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(ScaledBrownianMotionSystem(n_particles=8, alpha=0.5, random_state=0))

# Check that the mean squared displacement of scaled Brownian motion grows as `t^alpha`.
system = (
    ScaledBrownianMotionSystem(n_particles=4000, alpha=0.5)
    .set_params(solver=SDESolver(dt=0.001), random_state=0)
    .prepare()
)
trajectory = system.simulate(horizon=_horizon(10, 0.1))
squared = (trajectory.get_values('walkers.x') ** 2).mean(axis=1)
exponent = np.polyfit(np.log(trajectory.times[10:]), np.log(squared[10:]), 1)[0]
np.testing.assert_allclose(exponent, 0.5, rtol=0, atol=0.05)
