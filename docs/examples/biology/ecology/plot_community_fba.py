"""
# Community flux balance analysis

A community can do what its members cannot. One mutant of E. coli core lacks isocitrate dehydrogenase, and the other
lacks ammonium transport, so neither grows alone on glucose. Joined through a shared medium, each takes up what the
other secretes, 2-oxoglutarate one way and glutamate the other, and both grow.
"""

# %%
# The example builds `CommunityFBASystem`, which needs the extra `biology-metabolism`. The programs of the members merge
# through the medium, whose law holds the growth weighted by the abundances. The primary view is the bar chart of the
# fluxes of the first member.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.metabolism import CommunityInteraction, MetabolicCellElement, community_growth, load_network
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

BIOMASS_REACTION = 'Biomass_Ecoli_core'


CROSS_FED = ('EX_akg_e', 'EX_glu__L_e')


OPEN_UPTAKE = -1000.0


class CommunityFBASystem(BaseSystem):
    """Two members of the E. coli core system that share a medium.

    It needs the extra `biology-metabolism`.

    The programs of the members merge through a medium, and the joint program minimises the growth weighted by the
    abundances with its sign changed, recorded as `medium.objective_0` (Raman 2021, Section 11.1.3). By default one
    member lacks isocitrate dehydrogenase and takes up 2-oxoglutarate, and the other lacks ammonium transport and takes
    up glutamate, each from what the other secretes, so neither grows alone, and together both grow.
    `community_growth` gives SteadyCom and the cooperative trade-off of the same members. The pair is an illustration
    found on the E. coli core system: the consortium of Raman (Section 11.1.3.6) has four mutants that need amino
    acids, whose synthesis the core system does not hold.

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
    """

    _topics = ('community flux balance', 'SteadyCom', 'cross-feeding', 'linear program', 'metabolism', 'static')
    _extras = ('biology-metabolism',)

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
            growth=BIOMASS_REACTION,
            common_rate=self.common_rate,
        )
        return System(
            self.label,
            elements=[*members, Element('medium', values=joint.get_values())],
            interactions=[*networks, joint],
        )


SYSTEM = 'community_fba'
GROWTH = 'v_Biomass_Ecoli_core'

system = CommunityFBASystem().prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=0.0)

# %%
# Alone and together
# ------------------
# Each member alone should not grow, and together both should. Community FBA, where both grow at one rate, should grow
# no faster than joint FBA, where each has its own. SteadyCom should find a common rate with abundances that
# sum to one, and MICOM's trade-off should keep the growth of the community.

alone = [
    float(
        CommunityFBASystem(knockouts=(name,), abundances=(1.0,))
        .prepare()
        .simulate(horizon=0)
        .get_values('medium.objective_0')[0]
        * -1,
    )
    for name in ('ICDHyr', 'NH4t')
]
together = [float(trajectory.get_values(f'member_{index}.{GROWTH}')[0]) for index in range(2)]
community = -float(trajectory.get_values('medium.objective_0')[0])
balanced = CommunityFBASystem(common_rate=True).prepare().simulate(horizon=0)
balanced_rate = -float(balanced.get_values('medium.objective_0')[0])
steadycom = community_growth(system, medium={'EX_akg_e': 0.0, 'EX_glu__L_e': 0.0})
tradeoff = community_growth(CommunityFBASystem(knockouts=('', '')).prepare().system_, kind='tradeoff', fraction=1.0)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(['ΔICDHyr alone', 'ΔNH4t alone', 'ΔICDHyr together', 'ΔNH4t together'], [*alone, *together])
axes[0].tick_params(axis='x', rotation=20)
axes[0].set_ylabel('growth (1/h)')
axes[1].bar(
    ['joint FBA', 'community FBA', 'SteadyCom', 'wild-type trade-off'],
    [community, balanced_rate, steadycom.growth, tradeoff.growth],
)
axes[1].set_ylabel('community growth (1/h)')
fig.suptitle(f'Alone {max(alone):.3f}, together {community:.3f} 1/h; SteadyCom common rate {steadycom.growth:.3f} 1/h')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the cross-feeding mutants grow only together, and balanced
# growth gives both members one rate.


def _growth(**arguments):
    """Return the community growth and the growth of the members of a run."""
    trajectory = CommunityFBASystem(**arguments).prepare().simulate(horizon=0)
    members = [
        float(trajectory.get_values(f'member_{position}.{GROWTH}')[0])
        for position in range(len(arguments.get('knockouts', (0, 0))))
    ]
    return -float(trajectory.get_values('medium.objective_0')[0]), members


check_system(CommunityFBASystem())

# Check that each mutant alone has no growth, and that together both grow.
community, members = _growth()
assert community > 0.5
assert all(item > 0.1 for item in members)
for knockout in ('ICDHyr', 'NH4t'):
    alone, _ = _growth(knockouts=(knockout,), abundances=(1.0,))
    np.testing.assert_allclose(alone, 0.0, rtol=0.0, atol=1e-06)

# Check that two copies of the system share a medium, each with a glucose uptake of 10.
exchanges = {'EX_glc__D_e': -10.0}
community, members = _growth(knockouts=('', ''), exchanges=exchanges)
np.testing.assert_allclose(members, [0.8739, 0.8739], rtol=0.0, atol=0.0001)
np.testing.assert_allclose(community, 0.8739, rtol=0.0, atol=0.0001)
result = community_growth(
    CommunityFBASystem(knockouts=('', ''), exchanges=exchanges).prepare().system_,
    medium={'EX_glc__D_e': -10.0},
)
np.testing.assert_allclose(result.growth, 0.8739, rtol=0.0, atol=0.0001)
np.testing.assert_allclose(sum(result.abundances.values()), 1.0, rtol=1e-06, atol=1e-12)

# Check that balanced growth gives both members one rate, no faster than joint FBA.
joint, _ = _growth()
community, members = _growth(common_rate=True)
np.testing.assert_allclose(members[0], members[1], rtol=1e-06, atol=1e-12)
np.testing.assert_allclose(community, members[0], rtol=1e-06, atol=1e-12)
assert 0 < community <= joint + 1e-9

# Check the medium of a community against the value recorded before it moved to declared states.
community, _ = _growth(knockouts=('', ''), exchanges={'EX_glc__D_e': -10.0})
np.testing.assert_allclose(community, 0.8739215069684299, rtol=1e-09, atol=0.0)
