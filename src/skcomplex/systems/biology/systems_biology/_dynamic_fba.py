"""Dynamic flux balance analysis of a batch culture of the E. coli core system."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, CoSimulationSolver, RungeKuttaSolver
from ....core.errors import ValidationError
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

APPROACHES = ('static', 'direct')
GROWTH = 'Biomass_Ecoli_core'
GLUCOSE_EXCHANGE = 'EX_glc__D_e'
SYNCHRONISATION = 0.05
ODE_STEP = 0.005


class DynamicFBASystem(BaseSystem):
    """A batch culture of the E. coli core system.

    It needs the extra `metabolism`.

    The program solves for the fluxes with Michaelis-Menten glucose uptake and then the smallest total flux. By the
    static optimisation approach it solves in a discrete partition at every synchronisation point, and the biomass and
    the glucose integrate with the fluxes held (Raman 2021, Eqs. 9.8 and 9.9). By the direct approach it solves at every
    evaluation of the drift. Without glucose the program is infeasible, and the policy `'zero'` stops growth, so biomass
    grows in one phase and stays.

    `simulate()` runs to time 10 in frames 0.05 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import DynamicFBASystem
        >>> [system.label for system in DynamicFBASystem().prepare().system_.systems]
        ['fba', 'culture']
    """

    _horizon = np.arange(201) * SYNCHRONISATION

    _topics = ('dynamic flux balance', 'linear program', 'metabolism', 'batch culture', 'co-simulation')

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
