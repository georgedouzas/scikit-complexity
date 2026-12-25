"""
# Multiplicative noise

Free particles in a box `[0, L]` are kicked by noise whose amplitude grows across the box, as for a colloid whose
mobility depends on its position. Without forces the outcome depends on how the noise is read: in the Itô sense the
particles pile up where the noise is weak, in the anti-Itô sense, the one of physical particles at thermal
equilibrium, they spread evenly. The view shows eight particles in the Itô sense lingering near the quiet left wall.
"""

# %%
# The example builds `MultiplicativeNoiseSystem` in a box of length 10 whose noise amplitude grows from 0.1 to 1.9,
# read in the Itô sense. The Euler-Maruyama stepper takes steps of 0.01, the walls reflect the particles at every
# frame of 0.1, and the observer saves every tenth frame with the default blueprint, whose primary view is the time
# series of the positions.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import distribution
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, UpdateLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

SDE_SOLVER = SDESolver(dt=0.01)


class ModulatedParticleElement(Element):
    """Particles at the positions `x` in a box.

    Args:
        label:
            The label of the particles.

        x:
            The initial position, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.
    """

    def __init__(self, label: str, *, x: object = 50.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ModulatedNoiseInteraction(Interaction):
    """Noise whose amplitude grows across a box `[0, L]` whose walls reflect the particles.

    The noise amplitude is `sigma = s0 + ds (x / L - 1/2)`, read in the Itô, Stratonovich, or anti-Itô sense. The walls
    reflect the particles at every frame, so frames must be short against the time to cross the box. It is a colloid
    in a temperature gradient, or a particle whose mobility changes with its place.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles.

        s0:
            The noise amplitude at the middle of the box.

        ds:
            The change of the noise amplitude across the box.

        L:
            The length of the box.

        convention:
            The convention of the noise, `'ito'`, `'stratonovich'`, or `'anti-ito'`.
    """

    _law_classes = (NoiseLaw, UpdateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        s0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        ds: float = 1.8,
        L: Annotated[float, RealSet.open(0, oo)] = 100.0,
        convention: str = 'anti-ito',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.s0 = s0
        self.ds = ds
        self.L = L
        self.convention = convention

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the position of the target and its reflection at the walls.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x = s.target.x
        self.laws_ = [
            DynamicLaw(target=x, noise=s.s0 + s.ds * (x / s.L - 0.5), noise_params={'convention': self.convention}),
            DynamicLaw(target=x, update=where(x < 0, -x, where(x > s.L, 2 * s.L - x, x))),
        ]


class MultiplicativeNoiseSystem(BaseSystem):
    """Free particles in a box with position-dependent noise.

    The noise is read in the Itô, Stratonovich, or anti-Itô sense.

    Only the anti-Itô convention gives the flat stationary density of particles at thermal equilibrium without forces.
    The particles start at the middle of the box. The system has the positions `particles.x`.

    Args:
        n_particles:
            The number of independent particles.

        s0:
            The noise amplitude at the middle of the box.

        ds:
            The change of the noise amplitude across the box.

        L:
            The length of the box.

        convention:
            The convention of the noise, `'ito'`, `'stratonovich'`, or `'anti-ito'`.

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
        - Volpe and Wehr 2016
    """

    _topics = ('noise', 'sde', 'multiplicative noise', 'spurious drift')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        s0: float = 1.0,
        ds: float = 1.8,
        L: float = 100.0,
        convention: str = 'anti-ito',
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
        self.s0 = s0
        self.ds = ds
        self.L = L
        self.convention = convention

    def _build_system(self) -> System:
        """Return the system of free particles in a box with position-dependent noise."""
        noise = ModulatedNoiseInteraction(
            'noise',
            target='particles',
            s0=self.s0,
            ds=self.ds,
            L=self.L,
            convention=self.convention,
        )
        return System(
            self.label,
            elements=[ModulatedParticleElement('particles', x=self.L / 2, n_members=self.n_particles)],
            interactions=[noise],
        )


SYSTEM = 'multiplicative_noise'

system = MultiplicativeNoiseSystem(n_particles=8, L=10.0, convention='ito', random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(2991) * 0.1)

# %%
# Stationary densities of the three conventions
# ---------------------------------------------
# With the noise amplitude `sigma(x) = s0 + ds (x / L - 1/2)` the stationary density is `1 / sigma^2` in the Itô
# sense, `1 / sigma` in the Stratonovich sense, and flat in the anti-Itô sense. Pooled over 800 particles and the
# last half of the run, the histograms should follow these normalized densities.

grid = np.linspace(0, 10, 200)
sigma = 1.0 + 1.8 * (grid / 10 - 0.5)
fig, ax = plt.subplots(figsize=(7, 4))
for noise, power, color in (('ito', 2, 'tab:blue'), ('stratonovich', 1, 'tab:orange'), ('anti-ito', 0, 'tab:green')):
    system_n = MultiplicativeNoiseSystem(n_particles=800, L=10.0, convention=noise, solver=solver, random_state=1)
    run = system_n.prepare().simulate(horizon=np.arange(3001) * 0.1)
    histogram = distribution(
        run.get_values('particles.x')[1500::20].ravel(),
        kind='histogram',
        kind_params={'bins': 25},
    )
    edges, density = histogram.edges, histogram.density
    ax.stairs(density, edges, color=color, label=f'{noise}')
    expected = sigma**-power
    ax.plot(grid, expected / np.trapezoid(expected, grid), '--', color=color, label=f'1 / sigma^{power}')
ax.set_xlabel('position x')
ax.set_yscale('log')
ax.set_ylabel('probability density')
ax.set_title('Where the particles settle depends on the noise convention')
ax.legend(ncols=3, fontsize='small')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, each convention gives its stationary density.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(MultiplicativeNoiseSystem(n_particles=8, L=10.0, convention='ito', random_state=0))

# Check that the fraction in the low-noise half follows the stationary density of each convention.
for noise, left in [('ito', 0.75), ('stratonovich', np.log(2) / np.log(3)), ('anti-ito', 0.5)]:
    system = MultiplicativeNoiseSystem(n_particles=500, s0=1.0, ds=1.0, L=10.0, convention=noise, random_state=0)
    trajectory = system.prepare().simulate(horizon=_horizon(400, 0.05))
    positions = trajectory.get_values('particles.x')[2000:]
    np.testing.assert_allclose((positions < 5).mean(), left, rtol=0, atol=0.03)
