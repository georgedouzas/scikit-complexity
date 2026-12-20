"""
# Weakening Ornstein-Uhlenbeck process

Brownian particles are pulled back to the origin by a force that is linear near it but fades as `1 / x` far away. Most
of the time they jitter near the origin like an Ornstein-Uhlenbeck process, but now and then one wanders far out on a
long excursion, since the stationary density has power-law tails instead of Gaussian ones.
"""

# %%
# Four particles start at the origin with `k = 1`, `ell = 1`, and `D = 0.25`, and run for 200 time units. The
# default blueprint shows their positions as time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import sqrt
from scipy import integrate, stats

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, NoiseLaw, RateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class WeakeningParticleElement(Element):
    """Particles on the real line, each with its position `x`.

    Args:
        label:
            The label of the particles.

        x:
            The initial position, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

        space:
            The line the particles live on, whose axis `x` makes `x` their position, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class WeakeningForceInteraction(Interaction):
    """Brownian motion in a restoring force that weakens with distance, `dx = -k x / (1 + x²/ℓ²) dt + √(2D) dW`.

    Args:
        label:
            The label of the interaction.

        target:
            The particles whose positions `x` the force and the noise move.

        k:
            The stiffness of the force near the origin.

        ell:
            The distance where the force starts to weaken.

        D:
            The diffusion coefficient.
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'particles',
        k: float = 1.0,
        ell: float = 1.0,
        D: float = 0.25,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.ell = ell
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the restoring force and the noise as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        self.laws_: list[BaseLaw] = [
            RateLaw(x, -context.k * x / (1 + (x / context.ell) ** 2)),
            NoiseLaw(x, sqrt(2 * context.D)),
        ]


class WeakeningOrnsteinUhlenbeckSystem(BaseSystem):
    """Brownian particles held by a restoring force that weakens with distance.

    The particles follow `dx = -k x / (1 + x²/ℓ²) dt + √(2D) dW`. Near the origin the force is that of an
    Ornstein-Uhlenbeck process, and far from it the force decays as `1 / x`, so the stationary density `(1 + x²/ℓ²)^(-k
    ℓ² / 2D)` has power-law tails. The system has the positions `particles.x`.

    Args:
        n_particles:
            The number of independent particles, all started at the origin.

        k:
            The stiffness of the force near the origin.

        ell:
            The distance where the force starts to weaken.

        D:
            The diffusion coefficient.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Jensen 2023
    """

    _topics = ('random walk', 'sde', 'heavy tails', 'power law')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        k: float = 1.0,
        ell: float = 1.0,
        D: float = 0.25,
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
        self.n_particles = n_particles
        self.k = k
        self.ell = ell
        self.D = D

    def _build_system(self) -> System:
        """Return the system of the particles on a line and the force that holds them."""
        particles = WeakeningParticleElement('particles', n_members=self.n_particles, space=ContinuousSpace(n_dim=1))
        restoring = WeakeningForceInteraction('restoring', target='particles', k=self.k, ell=self.ell, D=self.D)
        return System(self.label, elements=[particles], interactions=[restoring])


SYSTEM = 'weakening_ornstein_uhlenbeck'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=16)
trajectory = (
    WeakeningOrnsteinUhlenbeckSystem(n_particles=4, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(4001) * 0.05)
)

# %%
# Power-law tails
# ---------------
# The stationary density is `p(x) ∝ (1 + x²/ℓ²)^(-k ℓ² / 2D)`, here `(1 + x²)^-2`, whose tails fall as `|x|^-4`. The
# positions of 500 particles pooled over the second half of a run of 200 time units should follow it out to
# `|x|` near 5, beyond which the run is too short to fill the slowly relaxing tail, far above the Gaussian of an
# Ornstein-Uhlenbeck process with the same stiffness near the origin, of variance `D / k = 0.25`.

ensemble = (
    WeakeningOrnsteinUhlenbeckSystem(n_particles=500, random_state=1).prepare().simulate(horizon=np.arange(4001) * 0.05)
)
positions = np.abs(ensemble.get_values('particles.x')[2000:].ravel())
edges = np.geomspace(0.05, 30, 40)
density, _ = np.histogram(positions, bins=edges, density=True)
centers = np.sqrt(edges[1:] * edges[:-1])
norm = integrate.quad(lambda x: (1 + x**2) ** -2, 0, np.inf)[0]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.loglog(centers, density, 'o', label='simulated, |x|')
ax.loglog(centers, (1 + centers**2) ** -2 / norm, 'k', label=r'$(1 + x^2)^{-2}$')
ax.loglog(centers, 2 * stats.norm.pdf(centers, 0, 0.5), 'k:', label='Ornstein-Uhlenbeck Gaussian')
ax.set_ylim(1e-6, 2)
ax.set_xlabel('distance from the origin |x|')
ax.set_ylabel('density')
ax.set_title('Stationary density with power-law tails')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the stationary density of the weakening process is
# Student's t.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(WeakeningOrnsteinUhlenbeckSystem(n_particles=4, random_state=0))

# Check that the stationary density is Student's t with `2 nu - 1` degrees of freedom, `nu = k ℓ² / 2D`.
positions = _run(WeakeningOrnsteinUhlenbeckSystem(n_particles=500, D=0.25), 20, dt=0.1).get_values('particles.x')[-100:]
expected = stats.t(df=3).ppf(0.95) / math.sqrt(3)
np.testing.assert_allclose(np.quantile(np.abs(positions), 0.9), expected, rtol=0.1, atol=0.0)
