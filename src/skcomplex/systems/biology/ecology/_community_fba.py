"""Community flux balance analysis of two E.

coli core members. The members are joined through a shared medium.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np

from ....core.components.elements import Element
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..common.metabolism import CommunityInteraction, MetabolicCellElement, load_network

GROWTH = 'Biomass_Ecoli_core'
CROSS_FED = ('EX_akg_e', 'EX_glu__L_e')
OPEN_UPTAKE = -1000.0


class CommunityFBASystem(BaseSystem):
    """Two members of the E. coli core system that share a medium.

    It needs the extra `metabolism`.

    The programs of the members merge through a medium, and the joint program minimises the growth weighted by the
    abundances with its sign changed, recorded as `medium.objective_0` (Raman 2021, Section 11.1.3). By default one
    member lacks isocitrate dehydrogenase and takes up 2-oxoglutarate, and the other lacks ammonium transport and takes
    up glutamate, each from what the other secretes, so neither grows alone, and together both grow.
    `community_growth` gives SteadyCom and the cooperative trade-off of the same members. The pair is an illustration
    found on the E. coli core system: the consortium of Raman (Section 11.1.3.6) has four mutants that need amino
    acids, whose synthesis the core system does not hold.

    `simulate()` runs to time 0 by default, in frames at the default spacing of its form.

    Args:
        knockouts:
            The reaction to close in each member, or the empty string for none.

        abundances:
            The abundance of each member.

        exchanges:
            The lower bound of the net exchange of the community, by reaction, or `None` for no net uptake of the
            cross-fed metabolites.

        common_rate:
            Whether the members grow at one specific rate, as in community FBA, rather than each at its own, as in joint
            FBA.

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
        MissingExtraError:
            The extra is not installed.

    References:
        - Raman 2021
        - Khandelwal et al. 2013
        - Chan et al. 2017
        - Diener et al. 2020

    Examples:
        >>> from skcomplex.systems.biology.ecology import CommunityFBASystem
        >>> trajectory = CommunityFBASystem().prepare().simulate(horizon=0.0)
        >>> round(-float(trajectory.get_values('medium.objective_0')[0]), 3)
        0.862
    """

    _horizon = 0.0

    _topics = ('community flux balance', 'SteadyCom', 'cross-feeding', 'linear program', 'metabolism', 'static')

    def __init__(
        self,
        *,
        knockouts: Sequence[str] = ('ICDHyr', 'NH4t'),
        abundances: Sequence[float] = (0.5, 0.5),
        exchanges: Mapping[str, float] | None = None,
        common_rate: bool = False,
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
        self.abundances = abundances
        self.exchanges = exchanges
        self.common_rate = common_rate

    def _build_system(self) -> System:
        """Return the system of two members of the E.

        coli core system that share a medium.
        """
        shared = dict(self.exchanges) if self.exchanges is not None else dict.fromkeys(CROSS_FED, 0.0)
        members, networks = [], []
        for position, knockout in enumerate(self.knockouts):
            network = load_network(
                'textbook',
                f'member_{position}',
                label=f'fba_{position}',
                needed_by='community_fba',
            ).set_params(objective={})
            values = network.get_values()
            for reaction in shared:
                if shared[reaction] >= 0:
                    values[f'lower_{network._get_identifier(reaction)}'] = OPEN_UPTAKE
            if knockout:
                identifier = network._get_identifier(knockout)
                values |= {f'lower_{identifier}': 0.0, f'upper_{identifier}': 0.0}
            members.append(MetabolicCellElement(network.cell, values=values))
            networks.append(network)
        joint = CommunityInteraction(
            'joint',
            members=tuple(member.label for member in members),
            medium='medium',
            abundances=tuple(self.abundances),
            exchanges=shared,
            growth=GROWTH,
            common_rate=self.common_rate,
        )
        return System(
            self.label,
            elements=[*members, Element('medium', values=joint.get_values())],
            interactions=[*networks, joint],
        )
