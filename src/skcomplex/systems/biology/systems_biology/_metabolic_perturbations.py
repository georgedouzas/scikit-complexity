"""Knock-outs of the E. coli core system.

COBRApy and StrainDesign run their analyses.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.metabolism import MetabolicCellElement, load_network


class MetabolicPerturbationsSystem(BaseSystem):
    """The E. coli core system with some genes knocked out.

    It needs the extra `metabolism`.

    A gene that is off closes the reactions whose rules need it (Raman 2021, Section 9.1). `cobra_measures` scans the
    deletions and adjusts the fluxes by MoMA and ROOM, `strain_design` finds OptKnock designs, and
    `production_scan` scans fluxes with an enforced product.

    Args:
        genes:
            The names of the genes to knock out.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        MissingExtraError:
            The extra is not installed.

    References:
        - Raman 2021
        - Segre et al. 2002
        - Shlomi et al. 2005
        - Burgard et al. 2003

    Examples:
        >>> from skcomplex.systems.biology.systems_biology import MetabolicPerturbationsSystem
        >>> trajectory = MetabolicPerturbationsSystem(genes=('b4025',), until=0.0).prepare().simulate()
        >>> round(float(trajectory.get_values('cell.v_Biomass_Ecoli_core')[0]), 3)
        0.863
    """

    _topics = ('flux balance', 'gene knock-out', 'linear program', 'metabolism', 'static')

    def __init__(
        self,
        *,
        genes: Sequence[str] = (),
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 0.0,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.genes = genes

    def _prepare(self, context: None = None) -> None:
        """Set the system of the E. coli core system with some genes knocked out.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        network = load_network('textbook', 'cell', needed_by='metabolic_perturbations')
        knocked = {network.get_gene_name(gene): 0.0 for gene in self.genes}
        cell = MetabolicCellElement('cell', values=network.get_values() | knocked)
        self.system_ = System(self.label, elements=[cell], interactions=[network])
