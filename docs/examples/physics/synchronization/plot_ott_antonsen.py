"""
# Ott-Antonsen

The order parameter of infinitely many Kuramoto oscillators obeys one exact equation: above the critical coupling
`K_c = 2 Δ` a small coherence grows along a sigmoid and settles at `r = sqrt(1 - 2 Δ / K)`.
"""

# %%
# The order parameter starts at `r = 0.1` with the coupling `K = 2` and the half width `Δ = 0.5` of the Lorentzian
# frequencies, so it settles at `sqrt(1/2)`. The default blueprint shows the real and imaginary parts of the mean field.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.oscillators import StuartLandauInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class OttAntonsenSystem(BaseSystem):
    """The Ott-Antonsen equation for the order parameter of Kuramoto oscillators.

    The oscillators are infinitely many.

    For natural frequencies with a Lorentzian distribution of center `omega` and half width `Delta`, the complex order
    parameter `z = x + i y` follows exactly `z' = (i omega - Delta) z + (K / 2)(1 - |z|²) z`, a Stuart-Landau oscillator
    with the growth rate `K / 2 - Delta` and the saturation `K / 2`. Its modulus settles at `sqrt(1 - 2 Delta / K)`
    above the critical coupling `K_c = 2 Delta`, and at 0 below it. The system has the real part `field.x` and the
    imaginary part `field.y` of the order parameter.

    Args:
        r:
            The initial modulus of the order parameter.

        K:
            The coupling strength.

        Delta:
            The half width of the distribution of natural frequencies.

        omega:
            The center of the distribution of natural frequencies.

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
        - Ott and Antonsen 2008
        - Bick et al. 2020
    """

    _topics = ('synchronization', 'ode', 'mean field', 'dimension reduction')

    def __init__(
        self,
        *,
        r: float = 0.1,
        K: float = 2.0,
        Delta: float = 0.5,
        omega: float = 0.0,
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
        self.r = r
        self.K = K
        self.Delta = Delta
        self.omega = omega

    def _build_system(self) -> System:
        """Return the system of the order parameter, a Stuart-Landau oscillator."""
        values = {'x': self.r, 'y': 0.0}
        flow = StuartLandauInteraction(
            'flow',
            target='field',
            mu=self.K / 2 - self.Delta,
            kappa=self.K / 2,
            omega=self.omega,
        )
        return System(self.label, elements=[Element('field', values=values)], interactions=[flow])


SYSTEM = 'ott_antonsen'

system = OttAntonsenSystem(r=0.1, K=2.0, Delta=0.5)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.1)

# %%
# Exact growth and the bifurcation diagram
# ----------------------------------------
# With `ω = 0` the modulus obeys `r' = (K / 2 - Δ) r - K r^3 / 2`, a logistic equation for `r^2` with the solution
# `r(t)^2 = r∞^2 / (1 + (r∞^2 / r0^2 - 1) exp(-(K - 2 Δ) t))`. The simulated growth should lie on it, and the final
# order parameters of a sweep of `K` should follow `sqrt(1 - 2 Δ / K)` above `K_c = 1` and vanish below.

times = np.asarray(trajectory.times)
r = np.hypot(np.ravel(trajectory.get_values('field.x')), np.ravel(trajectory.get_values('field.y')))
final = 1 - 2 * 0.5 / 2.0
exact = np.sqrt(final / (1 + (final / 0.1**2 - 1) * np.exp(-(2.0 - 1.0) * times)))
couplings = np.linspace(0.2, 5.0, 25)
settled = []
for coupling in couplings:
    run = OttAntonsenSystem(r=0.1, K=coupling, Delta=0.5).prepare().simulate(horizon=np.arange(401) * 0.5)
    settled.append(
        np.hypot(np.ravel(run.get_values('field.x'))[-1], np.ravel(run.get_values('field.y'))[-1]),
    )
grid = np.linspace(1.0, 5.0, 200)
fig, (growth, diagram) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(times, r, label='simulated')
growth.plot(times, exact, '--', color='black', label='exact')
growth.set_xlabel('time')
growth.set_ylabel('order parameter r')
growth.set_title('Growth of coherence at K = 2')
growth.legend()
diagram.plot(couplings, settled, 'o', label='simulated')
diagram.plot(grid, np.sqrt(1 - 1.0 / grid), color='black', label='sqrt(1 - 2Δ / K)')
diagram.set_xlabel('coupling K')
diagram.set_ylabel('final order parameter')
diagram.set_title('Supercritical onset at K_c = 2Δ = 1')
diagram.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the order parameter settles at
# `sqrt(1 - 2 Delta / K)` above `K_c = 2 Delta` and at 0 below.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(OttAntonsenSystem(r=0.1, K=2.0, Delta=0.5))
for K, expected in ((2.0, math.sqrt(0.5)), (0.8, 0.0)):
    x, y = _series(_run(OttAntonsenSystem(K=K), 80.0, 1.0), 'field.x', 'field.y')
    assert abs(math.hypot(x[-1], y[-1]) - expected) <= 1e-4
