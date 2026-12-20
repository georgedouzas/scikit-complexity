"""
# Totally asymmetric simple exclusion process

Particles hop one site to the right with probability `p` at every step, all at once, but only onto empty sites. With
`p < 1` a stopped particle blocks the ones behind it, so on a ring at half filling the traffic breaks into jams that
drift backwards while free particles move forwards. The space-time image shows the occupations of a ring of 200
sites over the last frames, one row per step with the earliest at the top.
"""

# %%
# The example builds `TASEPSystem` on a ring at density `0.5` with hop probability `p = 0.5`. The
# observer saves every frame with the default blueprint, whose primary view is the space-time image of the
# occupations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.laws.utils import draw, shift_member
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class ExclusionSiteElement(Element):
    """Sites of the totally asymmetric simple exclusion process.

    Every site is empty at 0 or holds one particle at 1.

    Args:
        label:
            The label of the site or the lane of sites.

        occupied:
            The initial occupation, or one occupation per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(
        self,
        label: str,
        *,
        occupied: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.occupied = occupied


class ParallelHopInteraction(Interaction):
    """Hops of particles to the next site of a lane, all at once.

    In one step every particle whose next site is empty hops to it with probability `p`. One draw decides the hop
    between two sites, and both sites read it, so particles are never lost or doubled. On a fixed boundary the last
    site has no next site. It is the parallel update of cars on a road, ribosomes on a messenger RNA, or molecular
    motors on a filament.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose value is `occupied`.

        p:
            The probability of a hop.

        boundary:
            `'periodic'` for a ring, or `'fixed'` for an open line.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        p: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        boundary: str = 'periodic',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.p = p
        self.boundary = boundary

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flow `hops` of the particles to the next site in one step.

        A particle leaves a site when it hops, and enters the next site with the draw of the site it left.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        occupied = context.target.occupied
        ahead = shift_member(occupied, 1, boundary=self.boundary)
        leaves = occupied * (1 - ahead) * draw('hop', 'bernoulli', p=context.p)
        self.laws_ = [UpdateLaw({occupied: -1, ahead: 1}, leaves, increment=True, label=self.label)]


class LaneEntryInteraction(Interaction):
    """Entry of particles at the first site of an open lane.

    In one step a particle enters the empty first site with probability `alpha`, as cars join a road from a ramp.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the first site, whose value is `occupied`.

        alpha:
            The probability of an entry.
    """

    def __init__(self, label: str, *, target: Role, alpha: Annotated[float, RealSet.closed(0, 1)] = 0.3) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the occupation of the first site after an entry.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        occupied = context.target.occupied
        enters = (1 - occupied) * draw('entry', 'bernoulli', p=context.alpha)
        self.laws_ = [UpdateLaw({occupied: +1}, enters, increment=True, label=self.label)]


class LaneExitInteraction(Interaction):
    """Exit of particles at the last site of an open lane.

    In one step the particle on the last site leaves with probability `beta`, as cars leave a road by an exit.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the last site, whose value is `occupied`.

        beta:
            The probability of an exit.
    """

    def __init__(self, label: str, *, target: Role, beta: Annotated[float, RealSet.closed(0, 1)] = 0.7) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the occupation of the last site after an exit.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        occupied = context.target.occupied
        leaves = occupied * draw('exit', 'bernoulli', p=context.beta)
        self.laws_ = [UpdateLaw({occupied: -1}, leaves, increment=True, label=self.label)]


class TASEPSystem(BaseSystem):
    """The totally asymmetric simple exclusion process with parallel update.

    The process runs on an open line or a ring.

    Every step all particles whose right neighbour is empty hop to it with probability `p` at once, with one draw for
    every pair of neighbouring sites. On an open line particles enter the first site with probability `alpha` and
    leave the last site with probability `beta`. On a ring at density `rho` the current is `(1 - sqrt(1 - 4 p rho (1 -
    rho))) / 2`. On an open line the entry and exit probabilities select the low-density, high-density, or
    maximal-current phase. The system has the occupations `lane.occupied`, and on an open line the expected entries
    `lane.entry` and exits `lane.exit` of every step.

    Args:
        n_sites:
            The number of sites.

        p:
            The probability of a hop.

        alpha:
            The probability of an entry at the left end of an open line.

        beta:
            The probability of an exit at the right end of an open line.

        ring:
            Whether the line is a ring instead of an open line.

        density:
            The initial fraction of occupied sites.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial occupations.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Derrida, Domany, and Mukamel 1992
        - Schütz 2001
        - Helbing 2001
    """

    _topics = ('lattice', 'stochastic', 'exclusion', 'traffic', 'nonequilibrium')

    def __init__(
        self,
        *,
        n_sites: int = 200,
        p: float = 0.5,
        alpha: float = 0.3,
        beta: float = 0.7,
        ring: bool = False,
        density: float = 0.5,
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
        self.n_sites = n_sites
        self.p = p
        self.alpha = alpha
        self.beta = beta
        self.ring = ring
        self.density = density

    def _build_system(self) -> System:
        """Return the lane with random occupied sites, its hops, and on an open line its entry and exit."""
        rng = check_random_state(self.random_state)
        occupied = np.zeros(self.n_sites)
        occupied[rng.choice(self.n_sites, round(self.density * self.n_sites), replace=False)] = 1.0
        boundary = 'periodic' if self.ring else 'fixed'
        lane = ExclusionSiteElement('lane', occupied=occupied, space=LatticeSpace(self.n_sites, boundary=boundary))
        interactions: list[Interaction] = [ParallelHopInteraction('hops', target='lane', p=self.p, boundary=boundary)]
        if not self.ring:
            interactions += [
                LaneEntryInteraction('entry', target='lane[0]', alpha=self.alpha),
                LaneExitInteraction('exit', target=f'lane[{self.n_sites - 1}]', beta=self.beta),
            ]
        return System(self.label, elements=[lane], interactions=interactions)


SYSTEM = 'tasep'

system = TASEPSystem(n_sites=200, p=0.5, ring=True, density=0.5, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=250)

# %%
# Fundamental diagram of the ring
# -------------------------------
# A particle at site `i` hops when the site ahead was empty and the site it left is empty at the next step, so the
# current is the number of such hops per site and step. For the parallel update the exact current on a ring at
# density `rho` is `J = (1 - sqrt(1 - 4 p rho (1 - rho))) / 2`, which is symmetric about half filling and peaks
# there. The measured currents for two hop probabilities should lie on these curves.


def current(occupied):
    """Return the mean number of hops per site and step of the occupations of a ring."""
    before, after = occupied[:-1], occupied[1:]
    hops = before * (1 - np.roll(before, -1, axis=1)) * (1 - after)
    return hops.sum(axis=1).mean() / occupied.shape[1]


densities = np.linspace(0.05, 0.95, 19)
grid = np.linspace(0.0, 1.0, 200)
fig, ax = plt.subplots(figsize=(7, 4))
for p, color in ((0.5, 'tab:blue'), (0.9, 'tab:orange')):
    measured = []
    for density in densities:
        system_p = TASEPSystem(n_sites=400, p=p, ring=True, density=density, random_state=1)
        run = system_p.prepare().simulate(horizon=1000)
        measured.append(current(run.get_values('lane.occupied')[200:]))
    ax.plot(densities, measured, 'o', color=color, label=f'simulation, p = {p}')
    ax.plot(grid, (1 - np.sqrt(1 - 4 * p * grid * (1 - grid))) / 2, color=color, label=f'exact, p = {p}')
ax.set_xlabel('density rho')
ax.set_ylabel('current J')
ax.set_title('Fundamental diagram of the parallel-update TASEP on a ring')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. On a ring the process keeps its particles and carries the exact
# parallel-update current in its hops, an open line keeps one particle at most per site, and its exits and flows carry
# the exact current.

check_system(TASEPSystem(n_sites=200, p=0.5, ring=True, density=0.5, random_state=0))
exact = (1 - np.sqrt(0.5)) / 2
occupied = TASEPSystem(n_sites=400, ring=True, p=0.5, random_state=0).prepare().simulate(horizon=1000)
occupied = occupied.get_lattice('lane.occupied')
current = ((occupied[:-1] == 1) & (occupied[1:] == 0)).sum(axis=1).mean() / 400
assert set(occupied.sum(axis=1)) == {200}
assert math.isclose(current, exact, rel_tol=0.03)
line = TASEPSystem(n_sites=100, random_state=0).prepare().simulate(horizon=200)
assert set(np.unique(line.get_lattice('lane.occupied'))) <= {0.0, 1.0}
ring = TASEPSystem(n_sites=400, ring=True, p=0.5, random_state=0).prepare().simulate(horizon=np.arange(501))
before, after = ring.get_lattice('lane.occupied')[50:-1], ring.get_lattice('lane.occupied')[51:]
ahead, filled = np.roll(before, -1, axis=1), np.roll(after, -1, axis=1)
hops = (before == 1) & (ahead == 0) & (filled == 1)
assert math.isclose(hops.sum(axis=1).mean() / 400, exact, rel_tol=0.03)
line = TASEPSystem(n_sites=100, alpha=0.6, beta=0.6, random_state=0).prepare().simulate(horizon=3000)
occupied = line.get_lattice('lane.occupied')[300:]
assert math.isclose(((occupied[:-1, -1] == 1) & (occupied[1:, -1] == 0)).mean(), exact, rel_tol=0.05)
for flow in ('lane.entry', 'lane.exit', 'lane.hops'):
    assert math.isclose(np.asarray(line.get_values(flow))[300:].mean(), exact, rel_tol=0.05)
