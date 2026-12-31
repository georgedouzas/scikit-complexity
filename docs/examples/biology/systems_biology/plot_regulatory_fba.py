"""
# Regulatory flux balance analysis

Flux balance alone would use glucose and acetate at once. Boolean gene rules alternate with the program, so glucose
represses the genes of acetate kinase and the culture uses its substrates in turn. Between them it waits for the rules
to release the genes, the lag of a diauxic shift.
"""

# %%
# The example builds `RegulatoryFBASystem`. The Boolean nodes and the
# program run in a discrete partition beside the differential equations of the culture. The primary view is the series
# of the biomass, the glucose, and the acetate.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.biology.metabolism import (
    BiomassElement,
    ExchangeInteraction,
    GrowthInteraction,
    MetabolicCellElement,
    SubstrateElement,
    SwitchInteraction,
    load_network,
)
from shared.biology.networks import BooleanNodeElement
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, CoSimulationSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable

GROWTH = 'Biomass_Ecoli_core'


GLUCOSE_EXCHANGE = 'EX_glc__D_e'


ACETATE_EXCHANGE = 'EX_ac_e'


ACETATE_GENES = ('b2296', 'b3115', 'b1849')


SYNCHRONISATION = 0.05


ODE_STEP = 0.005


REGULATORYFBA_SOLVER = CoSimulationSolver(sync_dt=SYNCHRONISATION, solvers={'culture': RungeKuttaSolver(dt=ODE_STEP)})


class GlucoseSensorInteraction(Interaction):
    """Boolean node that reads whether a substrate lies above a threshold.

    It reads the previous node instead when it belongs to a chain.

    Args:
        label:
            The label of the interaction.

        node:
            The path of the Boolean node.

        source:
            The path of what the node reads: a substrate with a threshold, or a Boolean node without one.

        threshold:
            The concentration above which the node turns on, or `None` for a node that copies another.
    """

    def __init__(
        self,
        label: str,
        *,
        node: str = 'node',
        source: str = 'source',
        threshold: float | None = None,
    ) -> None:
        super().__init__(label)
        self.node = node
        self.source = source
        self.threshold = threshold

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the node.

        Args:
            context:
                The namespace of the node and its source.
        """
        super()._prepare(context)
        if self.threshold is None:
            self.laws_: list[DynamicLaw] = [
                DynamicLaw(target=context.get_value(f'{self.node}.x'), update=context.get_value(f'{self.source}.x')),
            ]
        else:
            self.laws_ = [
                DynamicLaw(
                    target=context.get_value(f'{self.node}.x'),
                    update=where(context.get_value(f'{self.source}.c') > float(self.threshold), 1, 0),
                ),
            ]


class RegulatoryFBASystem(BaseSystem):
    """A batch culture on glucose and acetate with Boolean catabolite repression.

    Boolean rules alternate with the program (Raman 2021, Eq. 9.7). A node reads whether glucose lies above a threshold,
    a chain of nodes delays it, and while the last node is on it holds the genes of acetate kinase off through update
    laws. So the culture leaves acetate alone while glucose lasts, stops at depletion, and grows again on acetate after
    the lag of the chain.

    The alternation is that of Raman, but the rules are an illustration and not those of Covert et al. (2001): the genes
    of acetate kinase, the threshold, and the chain of nodes come from no source, and the diauxie of Raman is on glucose
    and lactose, which the E. coli core system cannot take up.

    Args:
        biomass:
            The initial biomass in gDW per L.

        glucose:
            The initial glucose in mM.

        acetate:
            The initial acetate in mM.

        threshold:
            The glucose above which the sensor is on, in mM.

        lag:
            The number of nodes after the sensor, each a synchronisation interval of delay.

        acetate_vmax:
            The largest acetate uptake in mmol per gDW per h.

        km:
            The half-saturation concentration of both substrates in mM.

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
    References:
        - Raman 2021
        - Covert et al. 2001
    """

    _topics = ('regulatory flux balance', 'boolean network', 'linear program', 'metabolism', 'diauxie', 'co-simulation')

    def __init__(
        self,
        *,
        biomass: float = 0.01,
        glucose: float = 10.0,
        acetate: float = 10.0,
        threshold: float = 0.1,
        lag: int = 10,
        acetate_vmax: float = 10.0,
        km: float = 0.015,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = REGULATORYFBA_SOLVER,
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
        self.biomass = biomass
        self.glucose = glucose
        self.acetate = acetate
        self.threshold = threshold
        self.lag = lag
        self.acetate_vmax = acetate_vmax
        self.km = km

    def _build_system(self) -> System:
        """Return the system of a batch culture with Boolean catabolite repression."""
        network = load_network('textbook', 'cell').set_params(
            parsimonious=True,
            infeasible='zero',
        )
        identifier = network._get_identifier(ACETATE_EXCHANGE)
        values = network.get_cell_values({f'lower_{identifier}': -float(self.acetate_vmax)})
        switches = {network.get_gene_name(gene): 0.0 for gene in ACETATE_GENES}
        constants = {name: value for name, value in values['constants'].items() if name not in switches}
        cell = MetabolicCellElement('cell', states=values['states'] | switches, constants=constants)
        nodes = [BooleanNodeElement(f'node_{position}', x=1) for position in range(self.lag + 1)]
        chain = [
            GlucoseSensorInteraction(
                f'delay_{position}',
                node=f'control/node_{position}',
                source=f'control/node_{position - 1}',
            )
            for position in range(1, self.lag + 1)
        ]
        return System(
            self.label,
            components=[
                GlucoseSensorInteraction(
                    'sensor',
                    node='control/node_0',
                    source='culture/glucose',
                    threshold=self.threshold,
                ),
                *chain,
                SwitchInteraction(
                    'repression',
                    node=f'control/node_{self.lag}',
                    cell='control/cell',
                    genes=ACETATE_GENES,
                ),
                ExchangeInteraction(
                    'glucose_uptake',
                    cell='control/cell',
                    biomass='culture/biomass',
                    substrate='culture/glucose',
                    reaction=GLUCOSE_EXCHANGE,
                    km=self.km,
                    interval=SYNCHRONISATION,
                ),
                ExchangeInteraction(
                    'acetate_uptake',
                    cell='control/cell',
                    biomass='culture/biomass',
                    substrate='culture/acetate',
                    reaction=ACETATE_EXCHANGE,
                    vmax=self.acetate_vmax,
                    km=self.km,
                    interval=SYNCHRONISATION,
                ),
                GrowthInteraction('growth', cell='control/cell', biomass='culture/biomass', reaction=GROWTH),
                System('control', components=[cell, *nodes, network]),
                System(
                    'culture',
                    components=[
                        BiomassElement('biomass', x=self.biomass),
                        SubstrateElement('glucose', c=self.glucose),
                        SubstrateElement('acetate', c=self.acetate),
                    ],
                ),
            ],
        )


SYSTEM = 'regulatory_fba'
FRAME = 0.05

blueprint = rrb.Blueprint(rrb.TimeSeriesView(origin='culture', name='culture'), collapse_panels=True)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
solver = CoSimulationSolver(sync_dt=FRAME, solvers={'culture': RungeKuttaSolver(dt=0.005)})
trajectory = RegulatoryFBASystem(solver=solver).prepare().simulate(horizon=np.arange(161) * FRAME, observers=[observer])

# %%
# Two phases with a lag
# ---------------------
# The acetate uptake should stay at zero while glucose lasts, and rise only after the delay of the Boolean chain, while
# the biomass stands still.

times = trajectory.times
biomass = trajectory.get_values('culture/biomass.x')
glucose = trajectory.get_values('culture/glucose.c')
acetate = trajectory.get_values('culture/acetate.c')
uptake = -trajectory.get_values('control/cell.v_EX_ac_e')
depleted = times[np.argmax(glucose <= 1e-3)]
released = times[np.argmax(uptake > 1e-6)]
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
axes[0].plot(times, glucose, label='glucose')
axes[0].plot(times, acetate, label='acetate')
axes[0].set_ylabel('concentration (mM)')
axes[0].legend()
axes[1].semilogy(times, biomass, label='biomass')
axes[1].axvspan(depleted, released, color='tab:gray', alpha=0.3, label='lag')
axes[1].set_xlabel('time (h)')
axes[1].set_ylabel('biomass (gDW/L)')
axes[1].legend()
fig.suptitle(f'Glucose is gone at {depleted:.2f} h, and acetate uptake starts at {released:.2f} h')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the regulation switches the culture from glucose to
# acetate.

THRESHOLD = 0.1


check_system(RegulatoryFBASystem(solver=solver))

# Acetate is untouched while glucose lasts, and that biomass grows in two phases with a lag.
trajectory = RegulatoryFBASystem().prepare().simulate(horizon=np.arange(161) * 0.05)
times = trajectory.times
glucose = trajectory.get_values('culture/glucose.c')
biomass = trajectory.get_values('culture/biomass.x')
uptake = -trajectory.get_values('control/cell.v_EX_ac_e')
assert np.all(np.allclose(uptake[glucose > THRESHOLD], 0.0, rtol=0, atol=1e-9))
assert np.max(uptake[glucose <= THRESHOLD]) > 1
growth = np.gradient(np.log(biomass), times)
depleted = times[np.argmax(glucose <= 1e-3)]
started = times[np.argmax(uptake > 1e-6)]
lag = (times > depleted) & (times < started)
assert started > depleted
assert np.all(np.abs(growth[lag][1:-1]) < 0.01)
assert biomass[times > started][-1] > biomass[lag][-1] * 1.05
