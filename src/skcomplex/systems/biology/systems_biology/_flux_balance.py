"""Flux balance analysis of Raman's toy network, or of the Escherichia coli core system.

The Escherichia coli core system needs the extra.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.metabolism import MetabolicCellElement, ToyFluxBalanceInteraction, load_network

NETWORKS = ('toy', 'ecoli')
OXYGEN_EXCHANGE = 'EX_o2_e'


class FluxBalanceSystem(BaseSystem):
    """Flux balance analysis of a metabolic network.

    It sets the fluxes of the network to maximise growth.

    The steady-state balances of the metabolites and the bounds of the reactions confine the fluxes, and the optimum of
    the growth flux sets them (Raman 2021, Section 8.6). The toy network of Table 8.2 reaches growth 50, set by the
    bound 1000 on `v6`. The E. coli core system needs the extra `metabolism`, and grows at 0.8739 h^-1 on glucose with
    oxygen and at 0.2117 h^-1 without.

    `simulate()` runs to time 0 by default, in frames at the default spacing of its form.

    Args:
        network:
            `'toy'` for Raman's toy network or `'ecoli'` for the E. coli core system.

        oxygen:
            The largest oxygen uptake of the E. coli core system.

        parsimonious:
            Whether to minimise the total absolute flux after growth.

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
            The network is unknown.

        MissingExtraError:
            The E. coli core system needs the extra, which is not installed.

    References:
        - Raman 2021
        - Orth et al. 2010

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import FluxBalanceSystem
        >>> trajectory = FluxBalanceSystem().prepare().simulate(horizon=0.0)
        >>> round(float(trajectory.get_values('cell.v_vbio')[0]), 6)
        50.0
    """

    _horizon = 0.0

    _topics = ('flux balance', 'linear program', 'metabolism', 'static')

    def __init__(
        self,
        *,
        network: str = 'toy',
        oxygen: float = 1000.0,
        parsimonious: bool = False,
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
        self.network = network
        self.oxygen = oxygen
        self.parsimonious = parsimonious

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.network not in NETWORKS:
            error_msg = (
                f'FluxBalanceSystem {self.label!r}: unknown network {self.network!r}. Use one of {", ".join(NETWORKS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of flux balance analysis of a metabolic network."""
        if self.network == 'toy':
            network = ToyFluxBalanceInteraction('fba', parsimonious=self.parsimonious)
            cell = MetabolicCellElement('cell', values=network.get_values())
            return System(self.label, elements=[cell], interactions=[network])
        network = load_network('textbook', 'cell', needed_by='flux_balance').set_params(
            parsimonious=self.parsimonious,
        )
        identifier = f'lower_{network._get_identifier(OXYGEN_EXCHANGE)}'
        cell = MetabolicCellElement('cell', values=network.get_values() | {identifier: -float(self.oxygen)})
        return System(self.label, elements=[cell], interactions=[network])
