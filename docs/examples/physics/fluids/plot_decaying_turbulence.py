"""
# Decaying two-dimensional turbulence

A random vorticity field on a periodic square evolves by the two-dimensional Navier-Stokes equations with a small
viscosity. In two dimensions energy flows to large scales and enstrophy, the mean squared vorticity, to small scales,
so vortices of the same sign merge into ever larger ones while thin filaments of vorticity are stretched and wiped out
by viscosity. The view shows the vorticity of a 128 x 128 lattice at the end of the run, a large vortex wrapped in
thin spiral filaments.
"""

# %%
# The example builds `DecayingTurbulenceSystem` with viscosity `nu = 0.001` and a random start built from the Fourier
# modes below 6. The catalog registers the fourth-order exponential time differencing stepper for this spectral system,
# so it is passed explicitly with steps of 0.05. The observer saves every frame of 0.2 with the default blueprint,
# whose primary view is the image of the vorticity.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.flows import incompressible_flow
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SplitSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

DECAYING_TURBULENCE_SOLVER = SplitSolver(method='etdrk4', dt=0.05)


class DecayingTurbulenceSystem(BaseSystem):
    """Decaying two-dimensional turbulence from a random vorticity field.

    The field lies on a periodic square of side 2 pi.

    Energy flows to large scales and enstrophy to small scales, where viscosity removes it, so vortices merge while the
    enstrophy decays faster than the energy. The system has the vorticity `flow.omega`.

    Args:
        shape:
            The number of sites along both axes.

        nu:
            The kinematic viscosity.

        modes:
            The largest wavenumber of the initial vorticity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial vorticity.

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
            The solver of the problem: `'auto'` for exponential steps of 0.05, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Kraichnan 1967
        - Satz 2022
    """

    _topics = ('field', 'turbulence', 'spectral', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        nu: float = 0.001,
        modes: int = 6,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DECAYING_TURBULENCE_SOLVER,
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
        self.shape = shape
        self.nu = nu
        self.modes = modes

    @staticmethod
    def _smooth_noise(shape: tuple[int, ...], modes: int, random_state: int | np.random.Generator | None) -> Array:
        """Return random values with only the Fourier modes below a wavenumber.

        The values are scaled to unit largest value.
        """
        rng = check_random_state(random_state)
        spectrum = np.fft.rfftn(rng.standard_normal(shape))
        frequencies = np.meshgrid(
            *[np.abs(np.fft.fftfreq(size, d=1.0 / size)) for size in shape[:-1]],
            np.fft.rfftfreq(shape[-1], d=1.0 / shape[-1]),
            indexing='ij',
        )
        spectrum[np.sqrt(sum(item**2 for item in frequencies)) > modes] = 0
        values = np.fft.irfftn(spectrum, s=shape, axes=range(len(shape)))
        return values / np.abs(values).max()

    def _build_system(self) -> System:
        """Return the system of a random vorticity field that decays."""
        shape = tuple(self.shape)
        vorticity = 5 * self._smooth_noise(shape, self.modes, self.random_state)
        return incompressible_flow(
            shape,
            nu=self.nu,
            vorticity=vorticity,
            label=self.label,
        )


SYSTEM = 'decaying_turbulence'

system = DecayingTurbulenceSystem(shape=(128, 128), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.2)

# %%
# Energy survives, enstrophy decays
# ---------------------------------
# The energy `E = sum |omega_k|^2 / (2 k^2)` and the enstrophy `Z = sum |omega_k|^2 / 2` of the Fourier modes are both
# conserved without viscosity. Viscosity removes them at the rates `2 nu Z` and `2 nu P`, with the palinstrophy `P`
# of the small scales, and the enstrophy cascade feeds `P`. The enstrophy should therefore fall much faster than the
# energy: by about an order of magnitude over the run, while the energy loses only a fraction.

vorticity = trajectory.get_values('flow.omega').reshape(-1, 128, 128)
spectrum = np.abs(np.fft.fft2(vorticity)) ** 2
wavenumbers = np.fft.fftfreq(128, d=1 / 128)
squared = wavenumbers[:, None] ** 2 + wavenumbers[None, :] ** 2
squared[0, 0] = np.inf
energy = (spectrum / squared).sum(axis=(1, 2))
enstrophy = spectrum.sum(axis=(1, 2))
times = trajectory.times
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(times, energy / energy[0], label='energy E / E(0)')
ax.plot(times, enstrophy / enstrophy[0], label='enstrophy Z / Z(0)')
ax.set_xlabel('time t')
ax.set_ylabel('relative to the start')
ax.set_title('Enstrophy decays much faster than energy')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(DecayingTurbulenceSystem(shape=(128, 128), random_state=0))
