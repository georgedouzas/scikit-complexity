"""
# Gompertz growth with a vascular carrying capacity

The tumour first fills its initial carrying capacity, and then grows together with the capacity that the vessels on
its surface keep raising.
"""

# %%
# The example builds `DynamicCarryingCapacitySystem` with the breast cancer fit of Padmanabhan et al., an initial volume
# of 1 mm³ and an initial capacity of 12.7 mm³, and runs it for 20 days. The observer saves every frame with the default
# blueprint, whose primary view is the time series of the volume and the capacity.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import log, oo
from sage.sets.real_set import RealSet

from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class VasculatureElement(Element):
    """Vasculature of a tumour.

    It sets the carrying capacity of the tumour.

    Args:
        label:
            The label of the vasculature.

        K:
            The initial carrying capacity.
    """

    def __init__(
        self,
        label: str,
        *,
        K: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.K = K


class VascularSupportInteraction(Interaction):
    """Gompertz growth under a carrying capacity that grows with the tumour.

    The vessels on the tumour surface raise the capacity.

    The tumour follows `dx/dt = r x log(K / x)` and the capacity `dK/dt = d x^(2/3)`.

    Args:
        label:
            The label of the interaction.

        tumour:
            The path of the tumour.

        vasculature:
            The path of the vasculature.

        r:
            The rate at which the growth slows.

        d:
            The rate at which the surface of the tumour raises the capacity.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        tumour: Role,
        vasculature: Role,
        r: Annotated[float, RealSet.open(0, oo)] = 2.63,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 0.829,
    ) -> None:
        super().__init__(label)
        self.tumour = tumour
        self.vasculature = vasculature
        self.r = r
        self.d = d

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the Gompertz growth of the tumour and the growth of the capacity.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        n, K = s.tumour.x, s.vasculature.K
        self.laws_ = [DynamicLaw(target=n, rate=s.r * n * log(K / n)), DynamicLaw(target=K, rate=s.d * n ** (2 / 3))]


class DynamicCarryingCapacitySystem(BaseSystem):
    """Gompertz growth under a carrying capacity that keeps rising.

    The vessels on the tumour surface keep raising the capacity.

    The tumour follows `dn/dt = r n log(K / n)` and the capacity `dK/dt = d n^(2/3)`, so the tumour first fills its
    initial capacity and then grows as fast as its vasculature, roughly as `t^3`. The defaults are the fit to breast
    cancer volumes in mm³ and days. The system has the volume `tumour.x` and the capacity `vessels.K`.

    Args:
        n:
            The initial volume.

        K:
            The initial carrying capacity.

        r:
            The rate at which the growth slows.

        d:
            The rate at which the surface of the tumour raises the capacity.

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
        - Hahnfeldt et al. 1999
    """

    _topics = ('tumour growth', 'ode', 'angiogenesis', 'sigmoid')

    def __init__(
        self,
        *,
        n: float = 1.0,
        K: float = 12.7,
        r: float = 2.63,
        d: float = 0.829,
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
        self.K = K
        self.r = r
        self.d = d

    def _build_system(self) -> System:
        """Return the system of Gompertz growth under a carrying capacity."""
        return System(
            self.label,
            elements=[PopulationElement('tumour', x=self.n), VasculatureElement('vessels', K=self.K)],
            interactions=[
                VascularSupportInteraction('support', tumour='tumour', vasculature='vessels', r=self.r, d=self.d),
            ],
        )


SYSTEM = 'dynamic_carrying_capacity'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = DynamicCarryingCapacitySystem().prepare().simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# Tumour and capacity
# -------------------
# Once the tumour has filled its capacity, `x` stays close to `K`, so `dK/dt = d x^(2/3)` gives `K^(1/3)` rising
# linearly at the rate `d / 3`, and the volume grows as the cube of time.

times = trajectory.times
volume, capacity = trajectory.get_values('tumour.x'), trajectory.get_values('vessels.K')
fig, (curves, cube) = plt.subplots(1, 2, figsize=(10, 4))
curves.plot(times, volume, label='tumour n')
curves.plot(times, capacity, label='capacity K')
curves.set_xlabel('time (days)')
curves.set_ylabel('volume (mm³)')
curves.set_title('The tumour follows its capacity')
curves.legend()
late = times > 5.0
slope = np.polyfit(times[late], np.cbrt(capacity[late]), 1)[0]
cube.plot(times, np.cbrt(capacity), label=f'simulated, slope {slope:.3f}')
cube.plot(
    times[late],
    np.cbrt(capacity[late][0]) + 0.829 / 3 * (times[late] - times[late][0]),
    '--',
    color='black',
    label='slope d / 3',
)
cube.set_xlabel('time (days)')
cube.set_ylabel('K^(1/3)')
cube.set_title('The cube root of the capacity rises linearly')
cube.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The capacity grows by `d n^(2/3)` and the tumour stays close to
# it once it has filled it.

check_system(DynamicCarryingCapacitySystem())


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)


def _run_precise(system, until, dt):
    """Return the trajectory of a system integrated tightly."""
    return system.set_params(solver=PRECISE).prepare().simulate(_frames(until, dt))


run = _run_precise(DynamicCarryingCapacitySystem(), until=20.0, dt=0.5)
n, K = run.get_values('tumour.x'), run.get_values('vessels.K')
assert np.all(np.diff(K) > 0)
assert K[-1] > 20 * K[0]
assert np.all(np.abs(np.log(n[run.times > 5.0] / K[run.times > 5.0])) < 0.1)
