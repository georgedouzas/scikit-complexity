"""Elementary flux modes and extreme pathways of a metabolic network.

The network is Raman's toy network by default.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.metabolism import MetabolicCellElement, ToyFluxBalanceInteraction


class ElementaryFluxModesSystem(BaseSystem):
    """The toy network of Raman whose steady-state cone `elementary_modes` enumerates.

    Every steady-state flux of the network is a non-negative combination of the elementary modes of its cone (Raman
    2021, Section 9.8). The toy network has two modes, through `v1` and through `v2` and `v3`, both with growth yield
    `1/12` on `A`, so the bound 1000 on `v6` limits the growth to 50 whichever route carries the flux.

    `simulate()` runs to time 0 by default, in frames at the default spacing of its form.

    Args:
        knockouts:
            The reactions to fix at zero.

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
        - Raman 2021
        - Schuster and Hilgetag 1994
        - Schilling et al. 2000
        - Gagneur and Klamt 2004

    Examples:
        >>> from skcomplex.core.analysis import elementary_modes
        >>> from skcomplex.systems.biology.systems_biology import ElementaryFluxModesSystem
        >>> analysis = elementary_modes(ElementaryFluxModesSystem().prepare().system_, scale_to='cell.v_b1')
        >>> analysis.modes.shape[0]
        2
    """

    _horizon = 0.0

    _topics = ('elementary flux modes', 'extreme pathways', 'linear program', 'metabolism', 'static')

    def __init__(
        self,
        *,
        knockouts: Sequence[str] = (),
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
        self.knockouts = knockouts

    def _build_system(self) -> System:
        """Return the system of the toy network of Raman."""
        closed = {f'{bound}_{name}': 0.0 for name in self.knockouts for bound in ('lower', 'upper')}
        network = ToyFluxBalanceInteraction('fba')
        cell = MetabolicCellElement('cell', values=network.get_values() | closed)
        return System(self.label, elements=[cell], interactions=[network])
