"""
# Penaeid shrimp

One shrimp eats, digests, breathes, and spawns under a year of changing food and water temperature, while its
carapace grows along von Bertalanffy's curve towards its asymptotic length.
"""

# %%
# The example builds `PenaeidShrimpSystem` and runs it for eight months of days. The observer saves every other frame
# with the default blueprint, whose primary view is the time series of the shrimp's stocks.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, exp

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.types import Observable

DAYS = (0.0, 29.2, 58.3, 87.5, 117.0, 146.0, 175.0, 204.0, 233.0, 263.0, 292.0, 321.0, 350.0)


FOOD = (695.0, 750.0, 750.0, 730.0, 720.0, 710.0, 710.0, 735.0, 685.0, 630.0, 665.0, 720.0, 710.0)


TEMPERATURE = (27.3, 29.5, 30.5, 26.5, 27.3, 28.8, 31.5, 29.5, 25.8, 27.5, 27.8, 29.5, 29.8)


ALLOMETRY = (
    (1.0, 1.9, 2.8, 3.7, 4.6, 5.5, 6.4, 7.3, 8.2, 9.1, 10.0),
    (0.15, 0.243, 0.327, 0.393, 0.474, 0.543, 0.615, 0.663, 0.708, 0.735, 0.75),
)


THERMAL = (
    (25.0, 25.7, 26.4, 27.1, 27.8, 28.5, 29.2, 29.9, 30.6, 31.3, 32.0),
    (0.902, 0.92, 0.951, 0.99, 1.02, 1.06, 1.08, 1.08, 1.09, 1.1, 1.1),
)


class PenaeidShrimpSystem(DynamicalSystem):
    """The growth of one penaeid shrimp from the juvenile stage.

    The growth is forced by the food and the water temperature.

    The individual ingests food up to a maximum ration set by its biomass and the water temperature, assimilates its
    gut content, respires, and spawns, while its gonads grow and its carapace length follows von Bertalanffy's curve
    `L(t) = L_inf (1 - exp(-K t))` from zero, which nears its asymptote after six to eight months. The gut content
    settles near `I / A_e`, the ingestion over the assimilation efficiency.

    The coefficients are those of the listing of Bala et al. (2017). With them the respiration of a juvenile at 28 C,
    `respiration exp(0.07 T) (phi B)^0.185`, is about half its biomass per day, more than its maximum ration, so the
    total biomass declines slowly while the gonads and the length grow. The weight gain the source describes needs a
    lower `respiration` coefficient, such as 0.02. The system has the states `shrimp.gut`, `shrimp.biomass`,
    `shrimp.gonads`, and `shrimp.length`.

    Args:
        gut:
            The initial gut content, in grams of dry weight.

        biomass:
            The initial total biomass, in grams of dry weight.

        ration:
            The factor of the maximum ration, lower for males.

        respiration:
            The coefficient of the weight-specific respiration, per day.

        L_inf:
            The asymptotic carapace length, in millimetres.

        K:
            The growth coefficient of the length, per day.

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
        - Franco et al. 2006
        - Bala et al. 2017
    """

    _topics = ('individual growth', 'bioenergetics', 'aquaculture', 'stocks and flows', 'ode')

    def __init__(
        self,
        *,
        gut: float = 0.5,
        biomass: float = 1.0,
        ration: float = 2.5,
        respiration: float = 0.05,
        L_inf: float = 29.9,
        K: float = 0.013,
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
            element='shrimp',
            label=label,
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
        self.gut = gut
        self.biomass = biomass
        self.ration = ration
        self.respiration = respiration
        self.L_inf = L_inf
        self.K = K

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'gut': self.gut,
            'biomass': self.biomass,
            'gonads': 0.0001,
            'length': 0.0,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'ration': self.ration,
            'k': 0.12,
            'assimilation': 0.8,
            'respiration': self.respiration,
            'phi': 5.0,
            'gsi': 0.05,
            'egg_weight': 2.0e-6,
            'L_inf': self.L_inf,
            'K': self.K,
        }

    def _get_equations(self) -> Equations:
        """Return the ingestion, assimilation, respiration, spawning, and growth laws."""
        return {
            'gut': lambda s: self._get_ingestion(s) - self._get_assimilated(s),
            'biomass': lambda s: self._get_assimilated(s) - self._get_respired(s) - self._get_spawning(s),
            'gonads': lambda s: s.get_value('shrimp.biomass') * s.get_value('gsi'),
            'length': lambda s: s.get_value('K') * (s.get_value('L_inf') - s.get_value('shrimp.length')),
        }

    def _get_food(self, s: SimpleNamespace) -> Expression:
        """Return `food` from the namespace of an equation."""
        return series(s.get_value('time'), DAYS, FOOD)

    def _get_temperature(self, s: SimpleNamespace) -> Expression:
        """Return `temperature` from the namespace of an equation."""
        return series(s.get_value('time'), DAYS, TEMPERATURE)

    def _get_max_ration(self, s: SimpleNamespace) -> Expression:
        """Return `max_ration` from the namespace of an equation."""
        return (
            series(s.get_value('shrimp.biomass'), *ALLOMETRY)
            * series(self._get_temperature(s), *THERMAL)
            * s.get_value('ration')
        )

    def _get_ingestion(self, s: SimpleNamespace) -> Expression:
        """Return `ingestion` from the namespace of an equation."""
        return self._get_max_ration(s) * (1 - exp(-s.get_value('k') * self._get_food(s)))

    def _get_assimilated(self, s: SimpleNamespace) -> Expression:
        """Return `assimilated` from the namespace of an equation."""
        return s.get_value('shrimp.gut') * s.get_value('assimilation')

    def _get_respired(self, s: SimpleNamespace) -> Expression:
        """Return `respired` from the namespace of an equation."""
        return (
            s.get_value('respiration')
            * exp(0.07 * self._get_temperature(s))
            * (s.get_value('shrimp.biomass') * s.get_value('phi')) ** 0.185
            * s.get_value('shrimp.biomass')
        )

    def _get_spawning(self, s: SimpleNamespace) -> Expression:
        """Return `spawning` from the namespace of an equation."""
        return 9.3 * s.get_value('shrimp.length') ** 2.8 * s.get_value('egg_weight')


SYSTEM = 'penaeid_shrimp'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = PenaeidShrimpSystem().prepare().simulate(observers=[observer], horizon=np.arange(241.0))

# %%
# Von Bertalanffy growth
# ----------------------
# The carapace length starts at zero and follows `dL/dt = K (L_inf - L)`, so it should lie on
# `L_inf (1 - exp(-K t))` with `L_inf = 29.9` mm and `K = 0.013` per day.

times = trajectory.times
fig, (length, stocks) = plt.subplots(1, 2, figsize=(11, 4.5))
length.plot(times, trajectory.get_values('shrimp.length'), label='model')
length.plot(times, 29.9 * (1 - np.exp(-0.013 * times)), '--', color='black', label='von Bertalanffy')
length.set_xlabel('day')
length.set_ylabel('carapace length (mm)')
length.set_title('Length growth')
length.legend()
for state in ('gut', 'biomass', 'gonads'):
    stocks.plot(times, trajectory.get_values(f'shrimp.{state}'), label=state)
stocks.set_xlabel('day')
stocks.set_ylabel('dry weight (g)')
stocks.set_title('Stocks of the shrimp')
stocks.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the carapace length follows von Bertalanffy's growth.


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


check_system(PenaeidShrimpSystem())

# Check that the carapace length follows `L_inf (1 - exp(-K t))` and the gut settles near `I / A_e`.
trajectory = _run_until(PenaeidShrimpSystem(), 60, dt=1.0)
times = trajectory.times
np.testing.assert_allclose(trajectory.get_values('shrimp.length'), 29.9 * (1 - np.exp(-0.013 * times)), rtol=1e-4)
assert 0.3 < trajectory.get_values('shrimp.gut')[-1] < 0.6
assert np.all(np.diff(trajectory.get_values('shrimp.gonads')) > 0)
