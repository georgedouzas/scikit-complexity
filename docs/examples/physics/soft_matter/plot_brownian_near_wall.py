"""
# Brownian motion near a wall

A colloid settles under gravity towards the bottom wall of its cell, but the fluid squeezed between the particle and
the wall slows its motion, so its diffusion coefficient vanishes as it approaches the wall. Released high above the
wall, the particle sinks and then wanders through a layer a few sedimentation lengths thick, its path smoothest when
it comes close to the wall. The view shows the height of the particle above the wall.
"""

# %%
# The example builds `BrownianNearWallSystem` with the diffusion coefficient `D0 = 1` far from the wall, the
# hindrance length `a = 1`, the settling velocity `0.2`, and the anti-Itô convention, released at height 20. The
# Euler-Maruyama stepper takes steps of 0.01 and the observer saves every frame of 1 with the default blueprint,
# whose primary view is the time series of the height.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import distribution
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw, UpdateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class WallParticleElement(Element):
    """Brownian particle at the distance `z` from a wall.

    Args:
        label:
            The label of the particle.

        z:
            The distance from the wall.
    """

    def __init__(self, label: str, *, z: Annotated[float, RealSet.closed_open(0, oo)] = 1.0) -> None:
        super().__init__(label)
        self.z = z


class WallMobilityInteraction(Interaction):
    """Settling of a Brownian particle on a wall that reflects it and slows its diffusion.

    The diffusion is `D(z) = D0 z² / (z² + a²)` at the distance `z` from the wall, and the drift is the settling
    velocity scaled by the same mobility, so `dz = -drift z |z| / (z² + a²) dt + sqrt(2 D(z)) dW`. The laws are
    symmetric about the wall at `z = 0`, which reflects the particle at every frame. It is a colloid settling on a
    microscope slide, or a protein near a membrane.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.

        D0:
            The diffusion coefficient far from the wall.

        a:
            The distance over which the wall slows diffusion.

        drift:
            The settling velocity far from the wall.

        convention:
            The convention of the noise, `'ito'`, `'stratonovich'`, or `'anti-ito'`.
    """

    _law_classes = (RateLaw, NoiseLaw, UpdateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        a: Annotated[float, RealSet.open(0, oo)] = 1.0,
        drift: float = 0.2,
        convention: str = 'anti-ito',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D0 = D0
        self.a = a
        self.drift = drift
        self.convention = convention

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift, the noise, and the reflection of the distance of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        z = s.target.z
        self.laws_ = [
            DynamicLaw(target=z.diff(t), rate=-s.drift * z * abs(z) / (z**2 + s.a**2)),
            DynamicLaw(
                target=z,
                noise=sqrt(2 * s.D0) * z / sqrt(z**2 + s.a**2),
                noise_params={'convention': self.convention},
            ),
            DynamicLaw(target=z, update=abs(z)),
        ]


class BrownianNearWallSystem(BaseSystem):
    """A Brownian particle that settles on a wall.

    Its diffusion slows near the wall, `D(z) = D0 z² / (z² + a²)`.

    The diffusion is a smooth form of the hydrodynamic hindrance that vanishes at the wall, and the drift is the
    settling velocity scaled by the same mobility. Diffusion that depends on the position makes the noise
    multiplicative, and the anti-Itô convention gives the equilibrium of physical particles. The laws are symmetric
    about the wall at `z = 0`, which reflects the particle at every frame. The system has the distance `particle.z`.

    Args:
        z:
            The initial distance from the wall.

        D0:
            The diffusion coefficient far from the wall.

        a:
            The distance over which the wall slows diffusion, such as the particle radius.

        drift:
            The settling velocity far from the wall.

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
        - Brenner 1961
        - Volpe and Wehr 2016
    """

    _topics = ('brownian motion', 'sde', 'multiplicative noise', 'hydrodynamics')

    def __init__(
        self,
        *,
        z: float = 1.0,
        D0: float = 1.0,
        a: float = 1.0,
        drift: float = 0.2,
        convention: str = 'anti-ito',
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
        self.z = z
        self.D0 = D0
        self.a = a
        self.drift = drift
        self.convention = convention

    def _build_system(self) -> System:
        """Return the system of a Brownian particle that settles on a wall."""
        mobility = WallMobilityInteraction(
            'mobility',
            target='particle',
            D0=self.D0,
            a=self.a,
            drift=self.drift,
            convention=self.convention,
        )
        return System(
            self.label,
            elements=[WallParticleElement('particle', z=self.z)],
            interactions=[mobility],
        )


SYSTEM = 'brownian_near_wall'

system = BrownianNearWallSystem(z=20.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(251.0))

# %%
# Barometric equilibrium
# ----------------------
# The drift is the settling velocity times the same mobility that sets the diffusion, so in the anti-Itô convention
# the particle reaches thermal equilibrium in gravity whatever the hindrance: the heights follow the barometric law
# `p(z) = (v / D0) exp(-v z / D0)` with the sedimentation length `D0 / v = 5`. A long run started at the wall should
# fill this exponential profile.

settling = BrownianNearWallSystem(z=1.0, solver=SDESolver(dt=0.02), random_state=1).prepare()
run = settling.simulate(horizon=np.arange(30001) * 0.5)
heights = run.get_values('particle.z')[200:]
histogram = distribution(heights, kind='histogram', kind_params={'bins': 30})
edges, density = histogram.edges, histogram.density
grid = np.linspace(0, edges[-1], 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.stairs(density, edges, fill=True, alpha=0.5, label='simulation')
ax.plot(grid, 0.2 * np.exp(-0.2 * grid), color='black', label='barometric law, D0 / v = 5')
ax.set_xlabel('height z above the wall')
ax.set_ylabel('probability density')
ax.set_title('Hindered diffusion still reaches the barometric equilibrium')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the particle stays off the reflecting wall.

check_system(BrownianNearWallSystem(z=20.0, random_state=0))

# Check that the particle near the reflecting wall keeps a positive distance and finite values.
values = (
    BrownianNearWallSystem(random_state=0).prepare().simulate(horizon=np.arange(101) * 0.1).get_values('particle.z')
)
assert np.all(np.isfinite(values))
assert values.min() >= 0.0
