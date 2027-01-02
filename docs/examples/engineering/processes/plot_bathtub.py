"""
# Bathtub

A bathtub holds one stock of water, with an inflow from the faucet and an outflow through the drain. The drain empties
the tub at five gallons per minute, and after five minutes the faucet opens at the same rate, so the level falls and
then holds.
"""

# %%
# The tub starts with 50 gallons, and the run lasts ten minutes. The blueprint shows the water in the tub.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.dynamics import StockFlowSystem
from shared.general.dynamics.types import FlowTable
from skcomplex.components.laws.utils import step, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable

INFLOW_START = 5.0


class BathtubSystem(StockFlowSystem):
    """A bathtub, one stock of water with an inflow and an outflow.

    The inflow is from the faucet and the outflow is through the drain. The drain empties the tub at `outflow` gallons
    per minute while there is water, and the faucet opens to `inflow` gallons per minute after five minutes. With equal
    flows the level falls for five minutes and then stays constant. The system has the water `tub.water` in gallons and
    the flows `tub.faucet` and `tub.drain` in gallons per minute, over minutes.

    Args:
        water:
            The initial water in the tub, in gallons.

        inflow:
            The inflow after five minutes, in gallons per minute.

        outflow:
            The outflow, in gallons per minute.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Meadows 2008
    """

    _topics = ('stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        water: float = 50.0,
        inflow: float = 5.0,
        outflow: float = 5.0,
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
            element='tub',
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
        self.water = water
        self.inflow = inflow
        self.outflow = outflow

    def _get_stocks(self) -> dict[str, object]:
        """Return the initial value of every stock by name."""
        return {
            'water': self.water,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the water."""
        return {
            'water': RealSet.closed_open(0, oo),
        }

    def _check(self) -> None:
        """Raise an error for a negative inflow or outflow.

        Raises:
            ValidationError:
                The inflow or the outflow is negative, named in the message.
        """
        super()._check()
        for name, value in (('inflow', self.inflow), ('outflow', self.outflow)):
            if value < 0:
                error_msg = f'The {name} of the system {self.label!r} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)

    def _get_quantities(self) -> dict[str, str]:
        """Return the quantity every stock holds, by name."""
        return {
            'water': 'water',
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
        return {
            'inflow': self.inflow,
            'outflow': self.outflow,
        }

    def _get_flows(self) -> FlowTable:
        """Return the faucet and drain flows of the tub."""
        return {
            'faucet': (None, 'water', lambda s: s.get_value('inflow') * step(s.get_value('time'), INFLOW_START)),
            'drain': ('water', None, lambda s: where(s.get_value('tub.water') > 0, s.get_value('outflow'), 0)),
        }


SYSTEM = 'bathtub'

blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/tub/water', name='water'),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = BathtubSystem().prepare().simulate(horizon=np.arange(21) * 0.5, observers=[observer])

# %%
# The stock integrates its flows
# ------------------------------
# The water is a stock and the faucet and the drain are flows, so the level changes at the faucet minus the drain.
# The level falls at five gallons per minute until the faucet opens, and then the two flows balance.

times = np.asarray(trajectory.times)
fig, (stock, flows) = plt.subplots(1, 2, figsize=(10, 4))
stock.plot(times, trajectory.get_values('tub.water'))
stock.set_xlabel('minutes')
stock.set_ylabel('gallons')
stock.set_title('The water in the tub')
flows.plot(times, trajectory.get_values('tub.faucet'), label='faucet')
flows.plot(times, trajectory.get_values('tub.drain'), '--', label='drain')
flows.set_xlabel('minutes')
flows.set_ylabel('gallons per minute')
flows.set_title('The flows')
flows.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the tub loses five gallons per minute until the faucet
# opens, then holds its level, recording its flows and conserving water.

check_system(BathtubSystem())

run = BathtubSystem().prepare().simulate(horizon=np.arange(21) * 0.5)
assert np.isclose(run.get_values('tub.water')[10], 25.0)
assert np.isclose(run.get_values('tub.water')[-1], 25.0)

run = BathtubSystem().prepare().simulate(np.arange(21) * 0.5, observers=[ConservationObserver()])
assert np.isclose(run.get_values('tub.drain')[0], 5.0)
assert np.isclose(run.get_values('tub.faucet')[0], 0.0)
assert np.isclose(run.get_values('tub.faucet')[-1], 5.0)
assert np.isclose(run.get_values('tub.water')[-1], 25.0)
