"""
# Von Bertalanffy growth

The tumour volume rises and levels off where its growth, which scales as a power of the volume, balances its loss,
which scales with the volume.
"""

# %%
# The example builds `VonBertalanffySystem` with the exponent `p = 2/3` of a proliferating rim and runs it for 40 days
# from 1 mm³. The observer saves every frame with the default blueprint, whose primary view is the time series of the
# volume.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.oncology_growth import PowerLawGrowthInteraction
from shared.biology.populations import MortalityInteraction, PopulationElement
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class VonBertalanffySystem(BaseSystem):
    """A tumour that grows by the balance of anabolism and catabolism.

    The growth is `dn/dt = r n^p - d n`.

    The volume tends to `(r / d)^(1/(1-p))`. The defaults are the fit to breast cancer volumes in mm³ and days. The
    system has the volume `tumour.x`.

    Args:
        n:
            The initial volume.

        r:
            The growth rate.

        p:
            The exponent of the growth, below 1.

        d:
            The loss rate.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Benzekry et al. 2014
        - von Bertalanffy 1957
    """

    _topics = ('tumour growth', 'ode', 'allometry')

    def __init__(
        self,
        *,
        n: float = 1.0,
        r: float = 2.32,
        p: float = 0.918,
        d: float = 0.808,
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
        self.n = n
        self.r = r
        self.p = p
        self.d = d

    def _build_system(self) -> System:
        """Return the system of a tumour that grows by the balance of anabolism and catabolism.

        The growth is `dn/dt = r n^p - d n`.
        """
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n)],
            interactions=[
                PowerLawGrowthInteraction('growth', target='tumour', r=self.r, p=self.p),
                MortalityInteraction('loss', target='tumour', d=self.d),
            ],
        )


SYSTEM = 'von_bertalanffy'

r, p, d = 2.32, 2 / 3, 0.808
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    VonBertalanffySystem(n=1.0, r=r, p=p, d=d).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.2)
)

# %%
# Closed-form solution
# --------------------
# The system `dn/dt = r n^p - d n` has the solution `(r / d + (n0^(1-p) - r / d) exp(-d (1-p) t))^(1/(1-p))`, which
# tends to the equilibrium `(r / d)^(1/(1-p))`. The simulated volume should lie on it.

times, volume = trajectory.times, trajectory.get_values('tumour.x')
exact = (r / d + (1.0 - r / d) * np.exp(-d * (1 - p) * times)) ** (1 / (1 - p))
fig, (curve, error) = plt.subplots(1, 2, figsize=(10, 4))
curve.plot(times, volume, label='simulated')
curve.plot(times, exact, '--', color='black', label='closed form')
curve.axhline((r / d) ** (1 / (1 - p)), color='grey', linestyle=':', label='equilibrium')
curve.set_xlabel('time (days)')
curve.set_ylabel('volume (mm³)')
curve.set_title('The volume levels off at the equilibrium')
curve.legend()
error.semilogy(times[1:], np.abs(volume[1:] / exact[1:] - 1))
error.set_xlabel('time (days)')
error.set_ylabel('relative error')
error.set_title('The simulation agrees with the closed form')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Von Bertalanffy growth follows its closed form and tends to `(r
# / d)^(1/(1-p))`.

check_system(VonBertalanffySystem(n=1.0, r=r, p=p, d=d))


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


run = _run_precise(VonBertalanffySystem(n=1.0, r=r, p=p, d=d), until=40.0, dt=1.0)
exact = (r / d + (1.0 - r / d) * np.exp(-d * (1 - p) * run.times)) ** (1 / (1 - p))
assert np.allclose(run.get_values('tumour.x'), exact, rtol=1e-6)
assert abs(run.get_values('tumour.x')[-1] / (r / d) ** 3 - 1) < 1e-2
