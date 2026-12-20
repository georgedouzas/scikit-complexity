"""
# Continuous-time random walk

The walkers jump by Gaussian steps after waiting times with no mean. Most walkers jump often, but some fall into long
waits and stay put, so the cloud spreads slower and slower and keeps a sharp peak at the origin.
"""

# %%
# The example builds `ContinuousTimeRandomWalkSystem` with 500 walkers in the plane, whose waiting times have the tail
# `tau^(-3/2)`, and simulates it to time 1000. Every walker renews on its own clock and jumps at its renewals, with no
# time grid. The observer saves every frame with the default blueprint, whose primary view shows the walkers.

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
from skcomplex.core.components.laws import JumpLaw
from skcomplex.core.components.laws.utils import draw
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class ContinuousTimeWalkerElement(Element):
    """Walkers at the positions `x` that wait and jump.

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


class WaitingJumpInteraction(Interaction):
    """Jumps by Gaussian steps after power-law waiting times.

    The waiting time is `tau0 r^(-1 / alpha)` for `r` uniform, and every jump adds a normal step of standard deviation
    `sigma` to every coordinate of the position `x`. It is a tracer trapped in a porous rock, a charge carrier in an
    amorphous semiconductor, or a molecule in a crowded cell.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

        alpha:
            The tail exponent of the waiting times, below 1 for waiting times without a mean.

        tau0:
            The shortest waiting time.

        sigma:
            The standard deviation of the jumps along every axis.
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.5,
        tau0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        sigma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.tau0 = tau0
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the jumps of the positions of the target after the waiting times.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        waiting = draw('wait', 'pareto', b=s.alpha, scale=s.tau0)
        reset = {
            item: item + draw(f'jump{index}', 'norm', loc=0, scale=s.sigma) for index, item in enumerate(s.target.x)
        }
        self.laws_ = [JumpLaw(waiting=waiting, reset=reset, label=self.label)]


class ContinuousTimeRandomWalkSystem(BaseSystem):
    """The continuous-time random walk.

    Gaussian jumps follow waiting times with the tail `tau^(-1 - alpha)`.

    For `alpha < 1` the waiting times have no mean, so the number of jumps grows as `t^alpha` and the ensemble mean
    squared displacement grows as `t^alpha`, slower than Brownian motion. The walkers renew on their own clocks. The
    system has the positions `walkers.x` and the jump count `jumps.renewals`.

    Args:
        n_walkers:
            The number of independent walkers.

        alpha:
            The tail exponent of the waiting times.

        tau0:
            The shortest waiting time.

        sigma:
            The standard deviation of the jumps along every axis.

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
        - Metzler and Klafter 2000
        - Montroll and Weiss 1965
        - Bertin 2021
    """

    _topics = ('anomalous diffusion', 'renewal process', 'subdiffusion', 'random walk')

    def __init__(
        self,
        *,
        n_walkers: int = 500,
        alpha: float = 0.5,
        tau0: float = 1.0,
        sigma: float = 1.0,
        n_dim: int = 2,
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
        self.n_walkers = n_walkers
        self.alpha = alpha
        self.tau0 = tau0
        self.sigma = sigma
        self.n_dim = n_dim

    def _build_system(self) -> System:
        """Return the system of walkers that wait power-law times and jump by Gaussian steps."""
        walkers = ContinuousTimeWalkerElement(
            'walkers',
            x=np.zeros((self.n_walkers, self.n_dim)),
            n_members=self.n_walkers,
        )
        jumps = WaitingJumpInteraction('jumps', target='walkers', alpha=self.alpha, tau0=self.tau0, sigma=self.sigma)
        return System(
            self.label,
            elements=[walkers],
            interactions=[jumps],
            space=ContinuousSpace(n_dim=self.n_dim),
        )


SYSTEM = 'continuous_time_random_walk'

system = ContinuousTimeRandomWalkSystem(n_walkers=500, alpha=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(201) * 5, observers=[observer])

# %%
# Subdiffusion from waiting times without a mean
# ----------------------------------------------
# With waiting times of tail exponent `alpha = 0.5`, the number of jumps up to time `t` grows as `t^alpha`, and so does
# the ensemble mean squared displacement, since every jump adds the same variance. Both curves should follow the
# dashed lines of slope 0.5 on log-log axes, well below the slope 1 of Brownian motion.

times = trajectory.times[1:]
squared = np.mean(np.sum(trajectory.get_values('walkers.x')[1:] ** 2, axis=-1), axis=1)
jumps = trajectory.get_values('jumps.renewals')[1:] / 500
slope = np.polyfit(np.log(times), np.log(squared), 1)[0]
fig, (displacement, counts) = plt.subplots(1, 2, figsize=(10, 4))
displacement.loglog(times, squared, label=f'trajectory, slope {slope:.2f}')
displacement.loglog(times, squared[-1] * (times / times[-1]) ** 0.5, '--', color='black', label='slope 0.5')
displacement.set_xlabel('time t')
displacement.set_ylabel('ensemble mean squared displacement')
displacement.set_title('Subdiffusion, <x^2> ~ t^alpha')
displacement.legend()
counts.loglog(times, jumps, label='mean number of jumps')
counts.loglog(times, jumps[-1] * (times / times[-1]) ** 0.5, '--', color='black', label='slope 0.5')
counts.set_xlabel('time t')
counts.set_ylabel('jumps per walker')
counts.set_title('The jumps grow as t^alpha')
counts.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the walkers subdiffuse as `t^alpha`.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(ContinuousTimeRandomWalkSystem(n_walkers=500, alpha=0.5, random_state=0))


def _exponent(trajectory, name, start):
    """Return the scaling exponent of the ensemble mean squared displacement after a time."""
    times = trajectory.times
    squared = np.mean(np.sum(trajectory.get_values(name) ** 2, axis=-1), axis=1)
    late = times > start
    return np.polyfit(np.log(times[late]), np.log(squared[late]), 1)[0]


# Check that 10000 walkers with waiting-time exponent 0.5 run to time 10000 spread as t^0.5.
system = ContinuousTimeRandomWalkSystem(n_walkers=10000, alpha=0.5, n_dim=1, random_state=0).prepare()
trajectory = system.simulate(horizon=_horizon(10000, 100))
np.testing.assert_allclose(_exponent(trajectory, 'walkers.x', 100), 0.5, rtol=0, atol=0.1)
