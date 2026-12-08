"""Dynamic flux balance analysis of two E. coli core strains on one medium.

The two strains compete for the medium.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, CoSimulationSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.metabolism import (
    BiomassElement,
    ExchangeInteraction,
    GrowthInteraction,
    MetabolicCellElement,
    SubstrateElement,
    load_network,
)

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

    It needs the extra `metabolism`.

    Each strain has its own program, uptake kinetics, and biomass, and they read one glucose pool (Raman 2021, Section
    11.1.3.4). The strain with the larger uptake grows faster, so its share rises until the glucose runs out. The two
    strains and their uptakes of 10 and 8 are an illustration of the framework, whose example in the source is the
    competition between Rhodoferax and Geobacter (Zhuang et al. 2011).

    `simulate()` runs to time 8 in frames 0.05 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.ecology import DynamicMultispeciesFBASystem
        >>> [element.label for element in DynamicMultispeciesFBASystem().prepare().system_.systems[1].elements]
        ['biomass_fast', 'biomass_slow', 'glucose']
    """

    _horizon = np.arange(161) * SYNCHRONISATION

    _topics = ('dynamic flux balance', 'competition', 'linear program', 'metabolism', 'co-simulation')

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
