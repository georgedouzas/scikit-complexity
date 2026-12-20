"""
# Cahn-Hilliard

A binary mixture quenched inside its spinodal separates into domains rich in one component or the other. The
composition can only diffuse, so the large domains grow by taking material from the small ones through the bulk, which
is slower than the motion of walls in the Allen-Cahn equation. The image shows the order parameter at the end of the
run: an interpenetrating labyrinth of yellow and purple domains of equal area.
"""

# %%
# The example builds `CahnHilliardSystem` on a periodic square of 64 sites with unit spacing, from noise of
# amplitude 0.05 around the critical composition 0. The catalog defaults integrate it with exponential time
# differencing, and the default blueprint shows the order parameter as an image, one frame every 10 time units.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.ordering import AllenCahnSystem
from skcomplex.core.analysis import spectrum
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class CahnHilliardSystem(BaseSystem):
    """The Cahn-Hilliard equation, System B.

    It is the conserved relaxation of an order parameter in a double well.

    The order parameter follows `phi_t = laplacian(-phi + phi^3 - kappa laplacian(phi))`, a diffusion down the
    gradient of the chemical potential of the same free energy as the Allen-Cahn equation. Inside the spinodal,
    `|mean| < 1 / sqrt(3)`, small noise decomposes into domains of `phi` near 1 and -1, which coarsen by diffusion
    through the bulk so that their size grows as `t^(1/3)`, while the mean of `phi` stays fixed.

    A positive temperature adds the thermal noise of System B, `div(sqrt(2 temperature) eta)`, which conserves the mean
    of `phi` as well. The field then uses finite differences, and an SDE solver such as `SDESolver` integrates
    it, with a step below `spacing^4 / (32 kappa)`. The system has the field `mixture.phi`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        length:
            The side of the domain.

        mean:
            The mean of the order parameter, which the dynamics conserve.

        kappa:
            The stiffness of the interfaces.

        temperature:
            The temperature of the conserved thermal noise, or 0 for the deterministic equation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial noise of amplitude 0.05.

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
            The solver of the problem: `'auto'` for exponential steps of 0.25 without noise, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Brauns and Marchetti 2024
        - Allen and Cahn 1979
        - Cahn and Hilliard 1958
        - Bray 1994
    """

    _topics = ('field', 'phase separation', 'coarsening', 'conserved', 'system b', 'spectral', 'pde', 'conserved noise')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        length: float = 64.0,
        mean: float = 0.0,
        kappa: float = 1.0,
        temperature: float = 0.0,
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
        self.shape = shape
        self.length = length
        self.mean = mean
        self.kappa = kappa
        self.temperature = temperature

    def _build_system(self) -> System:
        """Return the system of a phase field that relaxes and conserves its mean."""
        return AllenCahnSystem._get_ordering(
            self.label,
            shape=self.shape,
            length=self.length,
            mean=self.mean,
            kappa=self.kappa,
            random_state=self.random_state,
            conserved=True,
            step=0.25,
            temperature=self.temperature,
        )


SYSTEM = 'cahn_hilliard'

system = CahnHilliardSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(101) * 10, observers=[observer])

# %%
# Coarsening by diffusion
# -----------------------
# The domain size is `2 pi / <k>`, from the mean wavenumber of the structure factor. Coarsening by diffusion through
# the bulk, the Lifshitz-Slyozov law, makes it grow as `t^(1/3)`, so it should follow a line of slope 1/3 on log-log
# axes. The mean of the order parameter is conserved by the dynamics and should stay at its initial value.

phi = trajectory.get_lattice('mixture.phi')
times = trajectory.times
sizes = []
for field in phi[1:]:
    factor = spectrum(field - field.mean(), kind='structure-factor')
    sizes.append(2 * np.pi * factor.power.sum() / (factor.wavenumbers * factor.power).sum())
late = times[1:] >= 100
slope = np.polyfit(np.log(times[1:][late]), np.log(np.array(sizes)[late]), 1)[0]

fig, (growth, mean) = plt.subplots(1, 2, figsize=(10, 4))
growth.loglog(times[1:], sizes, 'o', markersize=3, label='domain size')
growth.loglog(times[1:][late], sizes[-1] * (times[1:][late] / times[-1]) ** (1 / 3), 'k--', label='t^(1/3)')
growth.set_xlabel('time')
growth.set_ylabel('domain size 2 pi / <k>')
growth.set_title(f'Domains grow with slope {slope:.2f}')
growth.legend()
mean.plot(times, phi.mean(axis=(1, 2)) - phi[0].mean())
mean.set_xlabel('time')
mean.set_ylabel('change of the mean order parameter')
mean.set_title('The order parameter is conserved')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, System B keeps the mean of the order parameter while its domains
# grow as `t^(1/3)`, also under conserved thermal noise, and the temperature is a parameter of the noise.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(CahnHilliardSystem(random_state=0))


def _mean_domain_size(field):
    """Return the domain size `2 pi / <k>` of a field from the mean wavenumber of its structure factor."""
    factor = spectrum(field - field.mean(), kind='structure-factor')
    return 2 * np.pi * factor.power.sum() / (factor.wavenumbers * factor.power).sum()


coarsening = CahnHilliardSystem(shape=(48, 48), length=48.0, mean=0.1, random_state=0)
run = coarsening.prepare().simulate(_horizon(1000, 100))
phi = run.get_lattice('mixture.phi')
np.testing.assert_allclose(phi.mean(axis=(1, 2)), phi[0].mean(), atol=1e-10)
assert np.abs(phi[-1]).max() > 0.9
sizes = [_mean_domain_size(field) for field in phi[1:]]
exponent = np.polyfit(np.log(run.times[1:]), np.log(sizes), 1)[0]
assert abs(exponent - 1 / 3) <= 0.08
thermal = CahnHilliardSystem(
    shape=(16, 16),
    length=16.0,
    mean=0.2,
    temperature=0.05,
    solver=SDESolver(dt=0.02),
    random_state=0,
)
phi = thermal.prepare().simulate(horizon=_horizon(20, 5)).get_lattice('mixture.phi')
np.testing.assert_allclose(phi.mean(axis=(1, 2)), phi[0].mean(), rtol=1e-9)
assert thermal.system_.elements[0].space.discretization == 'finite-difference'
deterministic = CahnHilliardSystem(shape=(16, 16), length=16.0, mean=0.2, random_state=0).prepare().system_
assert deterministic.elements[0].space.discretization == 'spectral'
assert np.abs(phi[-1] - phi[0]).max() > 0.1
built = CahnHilliardSystem(shape=(8, 8), temperature=0.01, random_state=0).prepare().system_
assert built.get_params()['noise__temperature'] == 0.01
