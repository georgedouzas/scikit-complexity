"""
# Associative thought process

A winners-take-all network stores memories as cliques of sites. Slow reservoirs make every memory a transient
attractor: once the reservoirs of the active clique run low, the activity hops to an associated clique that shares
sites with it, and the network runs through its memories one after the other.
"""

# %%
# The example builds `AssociativeThoughtProcessSystem` with the seven sites and six cliques of Gros (2015, figure
# 10.12), started in the clique (0, 1). The observer saves every frame with the default blueprint, whose primary view is
# the time series of the activities.

import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, atan, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    reduction,
    where,
)
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role

UNIT = RealSet.closed(0, 1)


CLIQUES = ((0, 1), (0, 6), (3, 6), (1, 2, 3), (4, 5, 6), (1, 2, 4, 5))


class AssociativeSiteElement(Element):
    """Sites of a dense homogeneous associative network, with an activity and a slow reservoir.

    Args:
        label:
            The label of the site or of the group of sites.

        x:
            The initial activity.

        phi:
            The initial reservoir.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | Array, UNIT] = 0.0,
        phi: Annotated[float | Array, UNIT] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x
        self.phi = phi


class ReservoirInteraction(Interaction):
    """Depletion and recovery of the reservoirs of the sites of an associative network.

    The reservoir `phi` of an active site, `x > x_c`, depletes as `dphi/dt = -gamma_minus phi`, and the reservoir of an
    inactive site recovers as `dphi/dt = gamma_plus (1 - phi) (1 - x / x_c)`. The network couples the activities.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose values are `x`, `phi`, `x_c`, `gamma_plus`, and `gamma_minus`.

        x_c:
            The activity above which a site is active.

        gamma_plus:
            The recovery rate of the reservoirs.

        gamma_minus:
            The depletion rate of the reservoirs.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        x_c: Annotated[float, RealSet.open(0, 1)] = 0.85,
        gamma_plus: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
        gamma_minus: Annotated[float, RealSet.closed_open(0, oo)] = 0.005,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.x_c = x_c
        self.gamma_plus = gamma_plus
        self.gamma_minus = gamma_minus

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        target, s = context.get_value(self.target), context
        recovery = s.get_value('gamma_plus') * (1 - target.phi) * (1 - target.x / s.get_value('x_c'))
        self.laws_ = [
            DynamicLaw(
                target=target.phi,
                rate=where(target.x > s.get_value('x_c'), -s.get_value('gamma_minus') * target.phi, recovery),
            ),
        ]


class CliqueCompetitionInteraction(Interaction):
    """Competition of the cliques of a winners-take-all network.

    The reservoirs of the sites gate the competition.

    Site `i` grows by `dx_i/dt = (1 - x_i) r_i` for a positive input `r_i` and decays by `dx_i/dt = x_i r_i` for a
    negative one, with `r_i = sum_j [f_w(phi_i) w_ij + z_ij f_z(phi_j)] x_j`. The excitatory links `w_ij > 0` join the
    sites of every clique, and every other pair inhibits with `z_ij = -|z|`. The reservoir functions `f(phi) = f_min +
    (1 - f_min) (atan((phi - phi_c) / width) - atan(-phi_c / width)) / (atan((1 - phi_c) / width) - atan(-phi_c /
    width))` switch off the excitation of a site whose own reservoir is low and the inhibition by a site whose
    reservoir is low.

    Args:
        label:
            The label of the interaction.

        sites:
            The path of the group of sites.

        w:
            The excitatory links, a symmetric matrix with zeros where sites inhibit each other.

        z:
            The strength of the inhibition.

        phi_w:
            The inflection point of the reservoir function of the excitation.

        phi_z:
            The inflection point of the reservoir function of the inhibition.

        width:
            The width of the reservoir functions.

        f_w_min:
            The floor of the reservoir function of the excitation.

        f_z_min:
            The floor of the reservoir function of the inhibition.
    """

    def __init__(
        self,
        label: str,
        *,
        sites: Role,
        w: Sequence[Sequence[float]] = ((0.0,),),
        z: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        phi_w: Annotated[float, RealSet.open(0, 1)] = 0.7,
        phi_z: Annotated[float, RealSet.open(0, 1)] = 0.15,
        width: Annotated[float, RealSet.open(0, oo)] = 0.05,
        f_w_min: Annotated[float, RealSet.closed(0, 1)] = 0.1,
        f_z_min: Annotated[float, RealSet.closed(0, 1)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.w = w
        self.z = z
        self.phi_w = phi_w
        self.phi_z = phi_z
        self.width = width
        self.f_w_min = f_w_min
        self.f_z_min = f_z_min

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth and decay of the activities.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        s = context
        site = s.get_value(self.sites)
        excitatory = np.asarray(self.w, dtype=float)
        inhibitory = np.where(excitatory > 0, 0.0, -1.0)
        np.fill_diagonal(inhibitory, 0.0)
        excitation = self._get_reservoir(
            site.phi,
            s.get_value('phi_w'),
            s.get_value('f_w_min'),
            s.get_value('width'),
        ) * reduction(site.x, weights=excitatory)
        inhibition = s.get_value('z') * reduction(
            self._get_reservoir(site.phi, s.get_value('phi_z'), s.get_value('f_z_min'), s.get_value('width')) * site.x,
            weights=inhibitory,
        )
        r = excitation + inhibition
        self.laws_: list[DynamicLaw] = [DynamicLaw(target=site.x, rate=where(r > 0, (1 - site.x) * r, site.x * r))]

    def _get_reservoir(self, phi: Expression, center: Expression, floor: Expression, width: Expression) -> Expression:
        """Return the sigmoidal reservoir function of a reservoir level."""
        lowest = atan(-center / width)
        return floor + (1 - floor) * (atan((phi - center) / width) - lowest) / (atan((1 - center) / width) - lowest)


class AssociativeThoughtProcessSystem(BaseSystem):
    """The dense homogeneous associative network of Gros.

    Its memories become active one after the other.

    Every memory is a clique of sites joined by excitatory links of strength `w`, and every other pair of sites inhibits
    each other with strength `z`. Without reservoirs the network is a winners-take-all network whose cliques are stable
    attractors. The reservoirs of an active clique deplete slowly, and once they are low the clique loses its excitation
    and its hold on the other sites, so the activity hops to an associated clique that shares sites with it. The
    memories become transient attractors, and the network runs through a sequence of them, an associative thought
    process. The default is the network of seven sites and six cliques of Gros (2015, figure 10.12). The system has the
    activities `sites.x` and the reservoirs `sites.phi`.

    Args:
        cliques:
            The memories, each a sequence of site indices.

        w:
            The strength of the excitatory links within a clique.

        z:
            The strength of the inhibition between sites of no common clique.

        x_c:
            The activity above which a site counts as active.

        gamma_plus:
            The recovery rate of the reservoirs.

        gamma_minus:
            The depletion rate of the reservoirs.

        start:
            The sites that are active at the start.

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
        - Gros 2007
        - Gros 2015
    """

    _topics = ('associative memory', 'transient attractors', 'winners-take-all', 'cognitive systems', 'ode')

    def __init__(
        self,
        *,
        cliques: Sequence[Sequence[int]] = CLIQUES,
        w: float = 0.15,
        z: float = 1.0,
        x_c: float = 0.85,
        gamma_plus: float = 0.005,
        gamma_minus: float = 0.005,
        start: Sequence[int] = (0, 1),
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
        self.cliques = cliques
        self.w = w
        self.z = z
        self.x_c = x_c
        self.gamma_plus = gamma_plus
        self.gamma_minus = gamma_minus
        self.start = start

    def _build_system(self) -> System:
        """Return the system of the dense homogeneous associative network of Gros."""
        size = 1 + max(max(clique) for clique in self.cliques)
        links = np.zeros((size, size))
        for clique in self.cliques:
            for first, second in combinations(clique, 2):
                links[first, second] = links[second, first] = self.w
        activities = np.zeros(size)
        activities[list(self.start)] = 1.0
        sites = AssociativeSiteElement(
            'sites',
            x=activities,
            phi=1.0,
            n_members=size,
        )
        competition = CliqueCompetitionInteraction(
            'competition',
            sites='sites',
            w=tuple(map(tuple, links.tolist())),
            z=self.z,
        )
        reservoirs = ReservoirInteraction(
            'reservoirs',
            target='sites',
            x_c=self.x_c,
            gamma_plus=self.gamma_plus,
            gamma_minus=self.gamma_minus,
        )
        return System(self.label, components=[sites, reservoirs, competition])


SYSTEM = 'associative_thought_process'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = AssociativeThoughtProcessSystem().prepare().simulate(horizon=np.arange(751) * 2, observers=[observer])

# %%
# Transient attractors
# --------------------
# Every lasting coalition of active sites should be one of the stored cliques, (0, 1), (0, 6), (3, 6), (1, 2, 3),
# (4, 5, 6), or (1, 2, 4, 5), and the reservoirs of a clique should fall while it is active and recover after.

activities, reservoirs = trajectory.get_values('sites.x'), trajectory.get_values('sites.phi')
fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
top.imshow(activities.T, aspect='auto', origin='lower', cmap='Greys', extent=(0, trajectory.times[-1], -0.5, 6.5))
top.set_ylabel('site')
top.set_title('Activities: the memories become active one after the other')
for site in range(activities.shape[1]):
    bottom.plot(trajectory.times, reservoirs[:, site], label=f'site {site}')
bottom.set_xlabel('time')
bottom.set_ylabel('reservoir phi')
bottom.legend(ncol=7, fontsize=7)
winners = [tuple(np.flatnonzero(row > 0.85)) for row in activities]
lasting = sorted({winner for winner in winners if len(winner) > 1 and winners.count(winner) > 20})
bottom.set_title(f'Lasting coalitions {lasting}', fontsize=9)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the lasting coalitions are the stored cliques visited in turn,
# and without depletion of the reservoirs the first clique stays.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt):
    """Return the trajectory of a system run until a time, every `dt`."""
    return system.prepare().simulate(_frames(until, dt))


check_system(AssociativeThoughtProcessSystem())

activities = _run_until(AssociativeThoughtProcessSystem(), 1500, dt=2.0).get_values('sites.x')
coalitions = [tuple(np.flatnonzero(row > 0.85)) for row in activities]
winners = [coalition for coalition in set(coalitions) if len(coalition) > 1 and coalitions.count(coalition) > 20]
assert {tuple(clique) for clique in CLIQUES} >= set(winners)
assert len(set(winners)) >= 4

activities = _run_until(AssociativeThoughtProcessSystem(gamma_minus=0.0), 1500, dt=2.0).get_values('sites.x')
np.testing.assert_allclose(activities[-1], [1, 1, 0, 0, 0, 0, 0], atol=1e-3)
