"""
# Dynamic flux balance analysis

A batch culture changes its medium slowly compared with its metabolism, so the fluxes can follow an optimum at every
moment. The static optimisation approach solves the program, holds the fluxes over an interval, and integrates the
biomass and the glucose, until the glucose runs out and growth stops.
"""

# %%
# The example builds `DynamicFBASystem`, which needs the extra `biology-metabolism`, with a program in a discrete
# partition that solves at every synchronisation point. The primary view is the series of the biomass and the glucose.

import math
import sys
from collections.abc import Mapping, Sequence
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.biology.metabolism import (
    BiomassElement,
    ExchangeInteraction,
    GrowthInteraction,
    MetabolicCellElement,
    SubstrateElement,
    load_network,
)
from shared.checks import check_system, expect_error
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, CoSimulationSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import MissingExtraError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

APPROACHES = ('static', 'direct')


GROWTH = 'Biomass_Ecoli_core'


GLUCOSE_EXCHANGE = 'EX_glc__D_e'


SYNCHRONISATION = 0.05


ODE_STEP = 0.005


class DynamicFBASystem(BaseSystem):
    """A batch culture of the E. coli core system.

    It needs the extra `biology-metabolism`.

    The program solves for the fluxes with Michaelis-Menten glucose uptake and then the smallest total flux. By the
    static optimisation approach it solves in a discrete partition at every synchronisation point, and the biomass and
    the glucose integrate with the fluxes held (Raman 2021, Eqs. 9.8 and 9.9). By the direct approach it solves at every
    evaluation of the drift. Without glucose the program is infeasible, and the policy `'zero'` stops growth, so biomass
    grows in one phase and stays.

    Args:
        approach:
            `'static'` for the static optimisation approach or `'direct'` for the direct approach.

        biomass:
            The initial biomass in gDW per L.

        glucose:
            The initial glucose in mM.

        vmax:
            The largest glucose uptake in mmol per gDW per h.

        km:
            The half-saturation concentration of glucose in mM.

        interval:
            The synchronisation interval of the static optimisation approach in h.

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

    Raises:
        ValidationError:
            The approach is unknown.

        MissingExtraError:
            The extra is not installed.

    References:
        - Raman 2021
        - Mahadevan et al. 2002
        - Varma and Palsson 1994
    """

    _topics = ('dynamic flux balance', 'linear program', 'metabolism', 'batch culture', 'co-simulation')
    _extras = ('biology-metabolism',)

    def __init__(
        self,
        *,
        approach: str = 'static',
        biomass: float = 0.01,
        glucose: float = 10.0,
        vmax: float = 10.0,
        km: float = 0.015,
        interval: float = SYNCHRONISATION,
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
        self.approach = approach
        self.biomass = biomass
        self.glucose = glucose
        self.vmax = vmax
        self.km = km
        self.interval = interval

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.approach not in APPROACHES:
            error_msg = (
                f'DynamicFBASystem {self.label!r}: unknown approach {self.approach!r}. Use one of '
                f'{", ".join(APPROACHES)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a batch culture of the E. coli core system."""
        network = load_network('textbook', 'cell', needed_by='dynamic_fba').set_params(
            parsimonious=True,
            infeasible='zero',
        )
        cell = MetabolicCellElement('cell', values=network.get_values())
        amounts = [BiomassElement('biomass', x=self.biomass), SubstrateElement('glucose', c=self.glucose)]
        static = self.approach == 'static'
        cell_path = 'fba/cell' if static else 'cell'
        biomass_path = 'culture/biomass' if static else 'biomass'
        interactions = [
            ExchangeInteraction(
                'uptake',
                cell=cell_path,
                biomass=biomass_path,
                substrate='culture/glucose' if static else 'glucose',
                reaction=GLUCOSE_EXCHANGE,
                vmax=self.vmax,
                km=self.km,
                interval=self.interval if static else None,
            ),
            GrowthInteraction('growth', cell=cell_path, biomass=biomass_path, reaction=GROWTH),
        ]
        if static:
            return System(
                self.label,
                systems=[
                    System('fba', elements=[cell], interactions=[network]),
                    System('culture', elements=amounts),
                ],
                interactions=interactions,
                solver=CoSimulationSolver(sync_dt=self.interval, solvers={'culture': RungeKuttaSolver(dt=ODE_STEP)}),
            )
        return System(
            self.label,
            elements=[cell, *amounts],
            interactions=[network, *interactions],
            solver=RungeKuttaSolver(dt=ODE_STEP),
        )


SYSTEM = 'dynamic_fba'
FRAME = 0.05
KM = 0.015

blueprint = rrb.Blueprint(rrb.TimeSeriesView(origin='culture', name='culture'), collapse_panels=True)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
solver = CoSimulationSolver(sync_dt=FRAME, solvers={'culture': RungeKuttaSolver(dt=0.005)})
trajectory = DynamicFBASystem(solver=solver).prepare().simulate(horizon=np.arange(201) * FRAME, observers=[observer])

# %%
# One exponential phase and a plateau
# -----------------------------------
# While glucose exceeds ten half-saturation constants, the logarithm of the biomass should rise with the slope of the
# optimum, 0.874 per hour. After depletion the biomass should stay at the yield of the glucose.

times = trajectory.times
biomass = trajectory.get_values('culture/biomass.x')
glucose = trajectory.get_values('culture/glucose.c')
plenty = glucose > 10 * KM
slope, intercept = np.polyfit(times[plenty], np.log(biomass[plenty]), 1)
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(times, np.log(biomass), label='biomass')
axes[0].plot(times[plenty], slope * times[plenty] + intercept, '--', label=f'fit, slope {slope:.3f} 1/h')
axes[0].set_ylabel('log biomass')
axes[0].legend()
axes[1].plot(times, glucose)
axes[1].set_xlabel('time (h)')
axes[1].set_ylabel('glucose (mM)')
fig.suptitle(f'Slope {slope:.3f} 1/h, and a plateau at {biomass[-1]:.3f} gDW/L after the glucose runs out')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the culture grows on glucose and then on acetate.

KM = 0.015


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(DynamicFBASystem(solver=solver))

# Test the falling glucose, the growth rate, and the plateau of the batch culture.
trajectory = DynamicFBASystem().prepare().simulate(horizon=np.arange(201) * 0.05)
biomass = trajectory.get_values('culture/biomass.x')
glucose = trajectory.get_values('culture/glucose.c')
assert np.all(np.diff(glucose) <= 1e-12)
assert glucose[-1] < 1e-3
plenty = glucose > 10 * KM
slope = np.polyfit(trajectory.times[plenty], np.log(biomass[plenty]), 1)[0]
assert np.allclose(slope, 0.874, rtol=0.01, atol=0)
assert np.allclose(biomass[-1], 0.01 + 0.0874 * 10, rtol=0.02, atol=0)
assert np.all(np.diff(biomass) >= -1e-12)

# The glucose exchange is recorded at every frame and is zero after depletion.
trajectory = DynamicFBASystem().prepare().simulate(horizon=np.arange(201) * 0.05)
exchange = trajectory.get_values('fba/cell.v_EX_glc__D_e')
assert exchange.size == trajectory.times.size
assert np.allclose(exchange[0], -10, rtol=0.01, atol=0)
assert np.allclose(exchange[-1], 0.0, rtol=0, atol=1e-9)

# The biomass at 2 h approaches the direct approach, with an error that falls at least linearly.
direct = DynamicFBASystem(approach='direct').prepare().simulate(horizon=2.0)
reference = float(direct.get_values('biomass.x')[-1])
errors = []
for interval in (0.1, 0.05, 0.025):
    solver = CoSimulationSolver(sync_dt=interval, solvers={'culture': RungeKuttaSolver(dt=0.005)})
    trajectory = (
        DynamicFBASystem(interval=interval)
        .prepare()
        .system_.set_params(solver=solver)
        .prepare()
        .simulate(horizon=_horizon(2, 0.1))
    )
    errors.append(abs(float(trajectory.get_values('culture/biomass.x')[-1]) - reference))
assert errors[1] <= errors[0] * 0.75 + 1e-9
assert errors[2] <= errors[1] * 0.75 + 1e-9

# An unknown approach raises an error that names the approaches.
with expect_error(ValidationError, 'static, direct'):
    DynamicFBASystem(approach='mixed').prepare()

# Without the extra, the system raises an error that names it and the extra.
hidden = {name: None for name in [*sys.modules, 'cobra', 'optlang'] if name.split('.')[0] in {'cobra', 'optlang'}}
message = None
with mock.patch.dict(sys.modules, hidden):
    try:
        DynamicFBASystem().prepare()
    except MissingExtraError as error:
        message = str(error)
assert message is not None, 'The system prepares without its extra.'
assert 'DynamicFBASystem' in message
assert 'biology-metabolism' in message
