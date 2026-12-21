"""
# Ricker

A population in discrete generations whose crowded generations leave fewer offspring settles on a fixed point at low
growth, and at high growth overshoots and crashes in cycles that double their period on the way to chaos.
"""

# %%
# The example builds `RickerSystem` with the growth factor `r = 14`, in the chaotic range, and the observer saves
# every generation with the default blueprint, whose primary view is the time series of the population.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class RickerGrowthInteraction(Interaction):
    """Ricker growth of a population in discrete generations, `x' = r x exp(-x)`.

    It overcompensates at high density.

    The size `x` is in units of the density at which the offspring of a generation peak, so a crowded generation
    leaves fewer offspring than a sparser one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the population.

        r:
            The growth factor at low density.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next generation `r x exp(-x)`.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        n = s.target.x
        self.laws_ = [UpdateLaw(n, s.r * n * exp(-n))]


class RickerSystem(BaseSystem):
    """Ricker's map of a population in discrete generations, `n' = r n exp(-n)`.

    It is chaotic for large `r`.

    The positive fixed point `n = ln r` is stable while `1 < r < e^2`. Beyond `e^2`, about 7.39, it loses stability to a
    two-cycle, and further period doublings lead to chaos near `r = 14.8`. The size stays positive for every `r`. The
    system has the population `population.x`.

    Args:
        n:
            The initial size, in units of the density at which the offspring peak.

        r:
            The growth factor at low density.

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
        - Ricker 1954
        - Dilão 2023
    """

    _topics = ('population', 'discrete map', 'period doubling', 'chaos')

    def __init__(
        self,
        *,
        n: float = 0.5,
        r: float = 2.0,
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

    def _build_system(self) -> System:
        """Return the system of Ricker's map of a population in discrete generations."""
        return System(
            self.label,
            elements=[PopulationElement('population', x=self.n)],
            interactions=[RickerGrowthInteraction('growth', target='population', r=self.r)],
        )


SYSTEM = 'ricker'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = RickerSystem(r=14.0).prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Period doubling
# ---------------
# The fixed point `n = ln r` is stable up to `r = e^2`, about 7.39, where it gives way to a two-cycle. The late
# generations of runs over a range of `r` should trace the period-doubling cascade, and the run above should lie in
# its chaotic band.

rates = np.linspace(1.5, 20.0, 150)
fig, (series, diagram) = plt.subplots(1, 2, figsize=(11, 4.5))
series.plot(trajectory.times, trajectory.get_values('population.x'), '.-')
series.set_xlabel('generation')
series.set_ylabel('population n')
series.set_title('r = 14')
for r in rates:
    late = RickerSystem(r=r).prepare().simulate(horizon=200).get_values('population.x')[-60:]
    diagram.plot(np.full(late.size, r), late, ',', color='black')
diagram.plot(rates[rates < np.e**2], np.log(rates[rates < np.e**2]), color='tab:red', label='fixed point ln r')
diagram.axvline(np.e**2, color='gray', linestyle='--', label='r = e^2')
diagram.set_xlabel('growth factor r')
diagram.set_ylabel('late generations')
diagram.set_title('Bifurcation diagram')
diagram.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and Ricker's map settles on its fixed point and then doubles
# its period.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


check_system(RickerSystem(r=14.0))

# Check that Ricker's map settles on `ln r` below `r = e^2` and on a two-cycle slightly above it.
stable = _run_until(RickerSystem(r=5.0), 200, dt=1).get_values('population.x')
np.testing.assert_allclose(stable[-1], np.log(5.0), rtol=1e-06, atol=1e-12)
cycle = _run_until(RickerSystem(r=9.0), 200, dt=1).get_values('population.x')
np.testing.assert_allclose(cycle[-1], cycle[-3], rtol=1e-06, atol=1e-12)
assert abs(cycle[-1] - cycle[-2]) > 1.0
