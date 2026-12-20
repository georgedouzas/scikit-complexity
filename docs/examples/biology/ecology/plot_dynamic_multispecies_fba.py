"""
# Dynamic multi-species metabolic system

Two strains of one network compete for one pool of glucose, each with its own program, uptake kinetics, and biomass. The
strain that takes up glucose faster grows faster, so its share rises for as long as the glucose lasts.
"""

# %%
# The example builds `DynamicMultispeciesFBASystem`, which needs the extra `biology-metabolism`. The primary view is the
# series of the biomass of the strains and the glucose.

from collections.abc import Mapping, Sequence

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
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, CoSimulationSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

GROWTH = 'Biomass_Ecoli_core'


GLUCOSE_EXCHANGE = 'EX_glc__D_e'


SYNCHRONISATION = 0.05


ODE_STEP = 0.005


DYNAMIC_MULTISPECIESFBA_SOLVER = CoSimulationSolver(
    sync_dt=SYNCHRONISATION,
    solvers={'culture': RungeKuttaSolver(dt=ODE_STEP)},
)


class DynamicMultispeciesFBASystem(BaseSystem):
    """Two E. coli core strains that differ in maximal glucose uptake on one medium.

    It needs the extra `biology-metabolism`.

    Each strain has its own program, uptake kinetics, and biomass, and they read one glucose pool (Raman 2021, Section
    11.1.3.4). The strain with the larger uptake grows faster, so its share rises until the glucose runs out. The two
    strains and their uptakes of 10 and 8 are an illustration of the framework, whose example in the source is the
    competition between Rhodoferax and Geobacter (Zhuang et al. 2011).

    Args:
        fast_vmax:
            The largest glucose uptake of the fast strain, in mmol per gDW per h.

        slow_vmax:
            The largest glucose uptake of the slow strain, in mmol per gDW per h.

        biomass:
            The initial biomass of each strain in gDW per L.

        glucose:
            The initial glucose in mM.

        km:
            The half-saturation concentration of glucose in mM.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        MissingExtraError:
            The extra is not installed.

    References:
        - Raman 2021
        - Zhuang et al. 2011
    """

    _topics = ('dynamic flux balance', 'competition', 'linear program', 'metabolism', 'co-simulation')
    _extras = ('biology-metabolism',)

    def __init__(
        self,
        *,
        fast_vmax: float = 10.0,
        slow_vmax: float = 8.0,
        biomass: float = 0.01,
        glucose: float = 10.0,
        km: float = 0.015,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = DYNAMIC_MULTISPECIESFBA_SOLVER,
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
        self.fast_vmax = fast_vmax
        self.slow_vmax = slow_vmax
        self.biomass = biomass
        self.glucose = glucose
        self.km = km

    def _build_system(self) -> System:
        """Return the system of two E. coli core strains that differ in glucose uptake."""
        cells = []
        networks = []
        interactions = []
        for name, vmax in (('fast', self.fast_vmax), ('slow', self.slow_vmax)):
            network = load_network(
                'textbook',
                f'cell_{name}',
                label=f'fba_{name}',
                needed_by='dynamic_multispecies_fba',
            ).set_params(parsimonious=True, infeasible='zero')
            cells.append(MetabolicCellElement(network.cell, values=network.get_values()))
            networks.append(network)
            interactions += [
                ExchangeInteraction(
                    f'uptake_{name}',
                    cell=f'fba/cell_{name}',
                    biomass=f'culture/biomass_{name}',
                    substrate='culture/glucose',
                    reaction=GLUCOSE_EXCHANGE,
                    vmax=vmax,
                    km=self.km,
                    interval=SYNCHRONISATION,
                ),
                GrowthInteraction(
                    f'growth_{name}',
                    cell=f'fba/cell_{name}',
                    biomass=f'culture/biomass_{name}',
                    reaction=GROWTH,
                ),
            ]
        return System(
            self.label,
            systems=[
                System('fba', elements=cells, interactions=networks),
                System(
                    'culture',
                    elements=[
                        BiomassElement('biomass_fast', x=self.biomass),
                        BiomassElement('biomass_slow', x=self.biomass),
                        SubstrateElement('glucose', c=self.glucose),
                    ],
                ),
            ],
            interactions=interactions,
        )


SYSTEM = 'dynamic_multispecies_fba'
FRAME = 0.05

blueprint = rrb.Blueprint(rrb.TimeSeriesView(origin='culture', name='culture'), collapse_panels=True)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
solver = CoSimulationSolver(sync_dt=FRAME, solvers={'culture': RungeKuttaSolver(dt=0.005)})
trajectory = (
    DynamicMultispeciesFBASystem(solver=solver).prepare().simulate(horizon=np.arange(161) * FRAME, observers=[observer])
)

# %%
# The share of the faster strain
# ------------------------------
# The share should rise from one half while glucose lasts, and then stay, since the strains grow no more.

times = trajectory.times
fast = trajectory.get_values('culture/biomass_fast.x')
slow = trajectory.get_values('culture/biomass_slow.x')
glucose = trajectory.get_values('culture/glucose.c')
share = fast / (fast + slow)
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(times, fast, label='fast strain')
axes[0].plot(times, slow, label='slow strain')
axes[0].set_ylabel('biomass (gDW/L)')
axes[0].legend()
axes[1].plot(times, share, label='share of the fast strain')
axes[1].plot(times, glucose / glucose[0], label='glucose, share of the start')
axes[1].set_xlabel('time (h)')
axes[1].legend()
fig.suptitle(f'The share of the fast strain rises from {share[0]:.2f} to {share[-1]:.2f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the share of the faster strain rises, and the glucose
# consumed follows the uptake of both strains.

check_system(DynamicMultispeciesFBASystem(solver=solver))

# Check the rising share of the faster strain, and that the glucose consumed follows the uptake of both strains, over
# the first half of the run to keep it short.
trajectory = DynamicMultispeciesFBASystem().prepare().simulate(horizon=np.arange(81) * 0.05)
times = trajectory.times
fast, slow = trajectory.get_values('culture/biomass_fast.x'), trajectory.get_values('culture/biomass_slow.x')
glucose = trajectory.get_values('culture/glucose.c')
share = fast / (fast + slow)
assert np.all(np.diff(share) >= -1e-12)
assert share[-1] > share[0]
consumed = 0.0
for name, amount in (('fast', fast), ('slow', slow)):
    exchange = -trajectory.get_values(f'fba/cell_{name}.v_EX_glc__D_e')
    consumed += np.sum(exchange[:-1] * 0.5 * (amount[:-1] + amount[1:]) * np.diff(times))
np.testing.assert_allclose(glucose[0] - glucose[-1], consumed, rtol=0.01, atol=0.0)
