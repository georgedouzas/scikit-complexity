"""
# Rayleigh-Bénard convection

A layer of fluid heated from below is unstable when buoyancy beats viscosity and heat diffusion, which happens above
the critical Rayleigh number `Ra_c = 27 pi^4 / 4 = 657.5` for free-slip walls. A tiny perturbation of the critical
mode then grows into steady convection rolls: warm fluid rises in one column, cold fluid sinks in the next, and the
temperature field takes the shape of the rolls. The view shows the temperature departure of a layer at `Ra = 2000`,
warm and cold plumes side by side.
"""

# %%
# The example builds `RayleighBenardSystem` at `Ra = 2000` and `Pr = 1` on a 32 x 32 lattice, which holds the
# layer and its mirror image for the free-slip walls. The catalog registers the fourth-order exponential time
# differencing stepper for this spectral system, so it is passed explicitly with steps of 0.005. The observer saves
# every frame of 0.05 with the default blueprint, here with the temperature as the primary view.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.flows import incompressible_flow
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SplitSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

RAYLEIGH_BENARD_SOLVER = SplitSolver(method='etdrk4', dt=0.005)


class RayleighBenardSystem(BaseSystem):
    """Rayleigh-Bénard convection between free-slip walls.

    The convection starts from a small perturbation of the critical mode.

    The layer has height 1 and width `2 sqrt(2)`, the wavelength of the critical mode, and convection sets in above `Ra
    = 27 pi^4 / 4`, about 657.5. The lattice holds twice the layer's height with odd states, which gives the free-slip
    walls. The default step `SplitSolver(method='etdrk4', dt=0.005)` is stable up to about `Ra = 4000`, and faster
    convection needs a smaller step, such as `SplitSolver(method='etdrk4', dt=0.0025)` at `Ra = 5000`. The system has
    the vorticity `flow.omega` and the temperature departure `flow.theta`.

    Args:
        Ra:
            The Rayleigh number.

        Pr:
            The Prandtl number.

        shape:
            The number of sites along the width and twice the height.

        amplitude:
            The amplitude of the initial temperature perturbation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for exponential steps of 0.005, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Rayleigh 1916
        - Chandrasekhar 1961
        - Mihailović et al. 2023
    """

    _topics = ('field', 'convection', 'instability', 'spectral', 'pde')

    def __init__(
        self,
        *,
        Ra: float = 1000.0,
        Pr: float = 1.0,
        shape: Sequence[int] = (32, 32),
        amplitude: float = 0.001,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = RAYLEIGH_BENARD_SOLVER,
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
        self.Ra = Ra
        self.Pr = Pr
        self.shape = shape
        self.amplitude = amplitude

    def _build_system(self) -> System:
        """Return the system of convection between free-slip walls from a small perturbation of the critical mode."""
        width, height = 2 * math.sqrt(2), 2.0
        x = (np.arange(self.shape[0]) * width / self.shape[0])[:, None]
        z = (np.arange(self.shape[1]) * height / self.shape[1])[None, :]
        temperature = self.amplitude * np.cos(math.pi / math.sqrt(2) * x) * np.sin(math.pi * z)
        return incompressible_flow(
            self.shape,
            (width, height),
            buoyancy={'Ra': self.Ra, 'Pr': self.Pr},
            walls=True,
            temperature=temperature,
            label=self.label,
        )


SYSTEM = 'rayleigh_benard'

system = RayleighBenardSystem(Ra=2000.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='flow/theta', interval=1)
solver = SplitSolver(method='etdrk4', dt=0.005)
trajectory = system.set_params(solver=solver).prepare().simulate(horizon=np.arange(201) * 0.05, observers=[observer])

# %%
# Onset of convection
# -------------------
# Below `Ra_c` every perturbation decays and the layer conducts heat at rest. Above it the critical mode grows until
# the nonlinear terms saturate it, at an amplitude that rises from zero as `sqrt(Ra - Ra_c)` near onset. The largest
# temperature departure at the end of runs on a 16 x 16 lattice should be negligible below `Ra_c` and finite above
# it, growing with the Rayleigh number.

rayleighs = np.array([500.0, 700.0, 900.0, 1300.0, 2000.0])
amplitudes = []
for rayleigh in rayleighs:
    run = (
        RayleighBenardSystem(Ra=rayleigh, shape=(16, 16))
        .set_params(solver=solver)
        .prepare()
        .simulate(horizon=np.arange(21) * 0.5)
    )
    amplitudes.append(np.abs(run.get_values('flow.theta')[-1]).max())
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(rayleighs, amplitudes, 'o-', label='largest temperature departure at t = 10')
ax.axvline(27 * np.pi**4 / 4, color='gray', linestyle='--', label='Ra_c = 657.5')
ax.set_xlabel('Rayleigh number Ra')
ax.set_ylabel('max |theta|')
ax.set_title('Convection sets in above the critical Rayleigh number')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Rayleigh and Prandtl numbers are parameters of
# the buoyancy, set by nested name.

check_system(RayleighBenardSystem(Ra=2000.0))
params = RayleighBenardSystem(shape=(8, 8), Ra=800.0, random_state=0).prepare().system_.get_params()
assert (params['buoyancy__Ra'], params['buoyancy__Pr'], params['viscosity__coefficient']) == (800.0, 1.0, 1.0)
