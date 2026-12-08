"""Driven lattice particles.

The module covers zero-range processes, the energy cascade on a tree, and exclusion with open boundaries.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN, Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import JumpLaw
from ....core.components.laws.utils import shift_member, where
from ....core.components.spaces import ContinuousSpace, LatticeSpace
from ....core.engine.backends import BaseBackend, NumbaBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

TREE_ASPECT = 0.7


class ParticleSiteElement(Element):
    """Site of a lattice of particles, holding the number `n` of particles or quanta.

    Args:
        label:
            The label of the site or the group.

        n:
            The initial number of particles.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ParticleSiteElement
        >>> ParticleSiteElement('site', n=3.0).n
        3.0
    """

    def __init__(
        self,
        label: str,
        *,
        n: Annotated[float, NN] = 0.0,
    ) -> None:
        super().__init__(label)
        self.n = n


class TreeNodeElement(Element):
    """Nodes of a tree that hold a number `n` of energy quanta each.

    Every node is drawn at a fixed position.

    Args:
        label:
            The label of the node or the group.

        n:
            The initial number of quanta, or one number per node.

        x:
            The position of the node in the drawing of the tree, or one position per node.

        n_members:
            The number of nodes, or `None` for one.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import TreeNodeElement
        >>> TreeNodeElement('root').n
        0.0
    """

    _visual = (
        'points',
        {'position': 'x', 'radius': 0.04, 'color_by': 'n', 'color_range': (0.0, 2.0), 'states': (), 'trail': 0},
    )

    def __init__(self, label: str, *, n: object = 0.0, x: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.n = n
        self.x = x


class ExclusionHopsInteraction(Interaction):
    """Hops of a particle from every site of a line to an empty neighbour.

    The particle hops to the right at rate `p` and to the left at `q`.

    No particle hops past the ends of the line, where the site on the right reads as full. Every site moves one
    particle to the site on its right, `JumpLaw(p n (1 - n'), {n: -1, n': 1})` with `n'` the site on the right, and
    back.

    Args:
        label:
            The label of the hops.

        sites:
            The group of sites, in line order.

        p:
            The rate of hops to the right.

        q:
            The rate of hops to the left.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ExclusionHopsInteraction
        >>> ExclusionHopsInteraction('hops', sites='lane').p
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        sites: Role,
        p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        q: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.p = p
        self.q = q

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops of a particle to the empty site on the right and back.

        Args:
            context:
                The namespace of the sites, the time `t`, and the parameters.
        """
        super()._prepare(context)
        n = context.sites.n
        right = shift_member(n, 1, boundary='fixed')
        full = shift_member(n, 1, boundary='fixed', fill=1.0)
        self.laws_ = [
            JumpLaw(context.p * n * (1 - full), {n: -1, right: 1}),
            JumpLaw(context.q * right * (1 - n), {right: -1, n: 1}),
        ]


class ReservoirInteraction(Interaction):
    """Reservoir that adds and removes particles at its sites.

    The reservoir adds one particle to each of its sites at rate `inflow` and removes one at rate `outflow`.

    A particle leaves only an occupied site. With exclusion a particle enters only an empty site. It is a transfer of
    one particle from the environment into every site, with jumps back to the environment at the outflow rate.

    Args:
        label:
            The label of the reservoir.

        sites:
            The sites in contact with the reservoir.

        inflow:
            The rate at which a particle enters a site.

        outflow:
            The rate at which a particle leaves an occupied site.

        exclusion:
            Whether a site holds at most one particle.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ReservoirInteraction
        >>> ReservoirInteraction('bath', sites=('lane[0]',), inflow=0.5).outflow
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        sites: tuple[Role, ...],
        inflow: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        outflow: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        exclusion: bool = False,
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.inflow = inflow
        self.outflow = outflow
        self.exclusion = exclusion

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the entries and the exits of a particle at every site.

        Under exclusion a particle enters only an empty site, and a particle leaves only an occupied one.

        Args:
            context:
                The namespace of the sites, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = []
        for site in context.sites:
            entry = context.inflow * (1 - site.n if self.exclusion else 1)
            self.laws_ += [
                JumpLaw(entry, {site.n: 1}),
                JumpLaw(context.outflow * where(site.n > 0, 1, 0), {site.n: -1}),
            ]


class ZeroRangeHopInteraction(Interaction):
    """Hop of one particle along a link.

    The particle hops forward at rate `p u(n)` and backward at rate `q u(n')`.

    The rate depends only on the occupation of the departure site, through `u(n) = 1 + b / n`. It is a transfer of one
    particle from the first site to the second, with jumps back at the reverse rate.

    Args:
        label:
            The label of the link.

        link:
            The departure and the arrival site of a forward hop.

        p:
            The forward rate scale.

        q:
            The backward rate scale.

        b:
            The strength of the decrease of `u(n)` with the occupation, 0 for a constant rate.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ZeroRangeHopInteraction
        >>> ZeroRangeHopInteraction('hop', link=['sites[0]', 'sites[1]']).b
        4.0
    """

    def __init__(
        self,
        label: str,
        *,
        link: tuple[Role, ...],
        p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        q: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
    ) -> None:
        super().__init__(label)
        self.link = link
        self.p = p
        self.q = q
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops forward from the first site of the link and back from the second.

        Args:
            context:
                The namespace of the two sites, the time `t`, and the parameters.
        """
        super()._prepare(context)
        first, second = context.link
        self.laws_ = [
            JumpLaw(context.p * self._get_departure_rate(first.n, context.b), {first.n: -1, second.n: 1}),
            JumpLaw(context.q * self._get_departure_rate(second.n, context.b), {second.n: -1, first.n: 1}),
        ]

    @staticmethod
    def _get_departure_rate(n: Expression, b: Expression) -> Expression:
        """Return the zero-range rate `u(n) = 1 + b / n` of a site with `n` particles.

        The rate is 0 for an empty site.
        """
        return where(n > 0, 1 + b / where(n > 0, n, 1), 0)


class ZeroRangeHopsInteraction(Interaction):
    """Hops of one particle from every site of a ring.

    The particle hops to the right at rate `p u(n)` and to the left at rate `q u(n)`.

    The rate depends only on the occupation `n` of the departure site, through `u(n) = 1 + b / n`. Every site moves one
    particle to the site on its right, `JumpLaw(p u(n), {n: -1, n': 1})` with `n'` the site on the right, and the site
    on the right moves one back at the rate `q u(n')`.

    Args:
        label:
            The label of the hops.

        sites:
            The group of sites, in ring order.

        p:
            The rate scale of hops to the right.

        q:
            The rate scale of hops to the left.

        b:
            The strength of the decrease of `u(n)` with the occupation, 0 for a constant rate.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ZeroRangeHopsInteraction
        >>> ZeroRangeHopsInteraction('hops', sites='sites').b
        4.0
    """

    def __init__(
        self,
        label: str,
        *,
        sites: Role,
        p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        q: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.p = p
        self.q = q
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops of a particle to the site on the right and back.

        Args:
            context:
                The namespace of the sites, the time `t`, and the parameters.
        """
        super()._prepare(context)
        n = context.sites.n
        right = shift_member(n, 1)
        self.laws_ = [
            JumpLaw(context.p * ZeroRangeHopInteraction._get_departure_rate(n, context.b), {n: -1, right: 1}),
            JumpLaw(context.q * ZeroRangeHopInteraction._get_departure_rate(right, context.b), {right: -1, n: 1}),
        ]


class ZeroRangeProcessSystem(BaseSystem):
    """The zero-range process on a ring.

    The process condenses above the critical density `1 / (b - 2)` for `b > 2`.

    A particle leaves a site with `n` particles at rate `u(n) = 1 + b / n`, to the right with weight `p` and to the left
    with weight `q`. The stationary distribution factorizes with the weights `f(n) = prod_k 1 / u(k)`, which decay as
    `n^-b`. Above the critical density a fluid at density `1 / (b - 2)` coexists with one site that holds the excess
    particles. The system has the occupations `sites.n`.

    `simulate()` runs to time 2000 in frames 10 apart by default.

    Args:
        n_sites:
            The number of sites.

        density:
            The number of particles per site.

        b:
            The strength of the decrease of the departure rate with the occupation.

        p:
            The rate scale of hops to the right.

        q:
            The rate scale of hops to the left.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial sites of the particles.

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
        - Evans and Hanney 2005
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ZeroRangeProcessSystem
        >>> system = ZeroRangeProcessSystem(n_sites=10, density=2.0).prepare().system_
        >>> float(system.elements[0].values['n'].sum()), len(system.interactions)
        (20.0, 1)
    """

    _horizon = np.arange(201) * 10.0

    _topics = ('zero-range process', 'condensation', 'nonequilibrium', 'jump process')

    def __init__(
        self,
        *,
        n_sites: int = 50,
        density: float = 3.0,
        b: float = 4.0,
        p: float = 1.0,
        q: float = 0.0,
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
        self.density = density
        self.b = b
        self.p = p
        self.q = q

    @staticmethod
    def _scatter(n_particles: int, n_sites: int, random_state: int | np.random.Generator | None) -> Array:
        """Return the occupations of sites that received a number of particles.

        The particles arrive one at a time on random sites.
        """
        sites = check_random_state(random_state).integers(0, n_sites, n_particles)
        return np.bincount(sites, minlength=n_sites).astype(float)

    def _build_system(self) -> System:
        """Return the zero-range process on a ring, with the particles scattered on random sites, run on Numba."""
        occupations = self._scatter(round(self.density * self.n_sites), self.n_sites, self.random_state)
        return System(
            self.label,
            elements=[Element('sites', values={'n': occupations}, space=LatticeSpace(self.n_sites))],
            interactions=[ZeroRangeHopsInteraction('hops', sites='sites', p=self.p, q=self.q, b=self.b)],
            backend=NumbaBackend(),
        )


class DissipativeZeroRangeSystem(BaseSystem):
    """The dissipative zero-range process on a tree.

    Energy is injected at the root and lost at the leaves.

    Level `j` of the tree has `m^(j - 1)` nodes, each with `m` branches to the next level. A quantum `epsilon0` of
    energy crosses a branch between levels `j` and `j + 1` at rate `nu_j = nu k_j^alpha`, `k_j = m^(j - 1)`, in either
    direction from an occupied node. A reservoir at the inverse temperature `beta_ext` exchanges quanta with the root,
    adding one at rate `nu exp(-beta_ext epsilon0)` and removing one at rate `nu`, and every leaf loses a quantum at the
    rate `dissipation`. The stationary distribution is a product of geometric laws `z_j^n`, with `z_j` the solution of
    the linear balance of the currents `nu_j (z_j - z_(j + 1))` at every level, and the injected flux is `nu
    (exp(-beta_ext epsilon0) - z_1)`. The system has the quanta `nodes.n` of the nodes in breadth-first order, from the
    root to the leaves.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_levels:
            The number of levels `M`.

        branches:
            The number `m` of branches of every node above the leaves.

        nu:
            The rate scale of transfers and of the exchange with the reservoir.

        alpha:
            The exponent of the growth of the transfer rate with the pseudo wave number `k_j`.

        beta_ext:
            The inverse temperature of the reservoir.

        epsilon0:
            The quantum of energy.

        dissipation:
            The rate at which every leaf loses a quantum.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Bertin 2021
        - Bertin 2005

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import DissipativeZeroRangeSystem
        >>> system = DissipativeZeroRangeSystem(n_levels=3, branches=3).prepare().system_
        >>> system.elements[0].n_members, len(system.interactions)
        (13, 14)
    """

    _horizon = np.arange(201.0)

    _topics = ('zero-range process', 'energy cascade', 'nonequilibrium', 'tree', 'jump process')

    def __init__(
        self,
        *,
        n_levels: int = 5,
        branches: int = 2,
        nu: float = 1.0,
        alpha: float = 0.5,
        beta_ext: float = 1.0,
        epsilon0: float = 1.0,
        dissipation: float = 1.0,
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
        self.n_levels = n_levels
        self.branches = branches
        self.nu = nu
        self.alpha = alpha
        self.beta_ext = beta_ext
        self.epsilon0 = epsilon0
        self.dissipation = dissipation

    @staticmethod
    def _get_level_start(level: int, branches: int) -> int:
        """Return the index of the first node of a level of a tree.

        The levels are counted from level 1, in breadth-first order.
        """
        return (branches ** (level - 1) - 1) // (branches - 1)

    @staticmethod
    def _get_tree_layout(n_levels: int, branches: int) -> Array:
        """Return the drawing positions of the nodes of a tree in breadth-first order.

        The positions lie on ellipses around the root.
        """
        rings = []
        for level in range(1, n_levels + 1):
            width = branches ** (level - 1)
            radius = (level - 1) / max(n_levels - 1, 1)
            angles = 2 * np.pi * (np.arange(width) + 0.5) / width
            rings.append(radius * np.column_stack([np.cos(angles), TREE_ASPECT * np.sin(angles)]))
        return np.concatenate(rings)

    def _build_system(self) -> System:
        """Return the nodes of the tree, the transfers between levels, the injection, and the dissipation."""
        n_nodes = self._get_level_start(self.n_levels + 1, self.branches)
        nodes = TreeNodeElement('nodes', x=self._get_tree_layout(self.n_levels, self.branches), n_members=n_nodes)
        interactions: list[BaseInteraction] = []
        for level in range(1, self.n_levels):
            rate = self.nu * float(self.branches ** (level - 1)) ** self.alpha
            start, below = self._get_level_start(level, self.branches), self._get_level_start(level + 1, self.branches)
            for index in range(self.branches ** (level - 1)):
                for branch in range(self.branches):
                    child = below + self.branches * index + branch
                    link = (f'nodes[{start + index}]', f'nodes[{child}]')
                    interactions.append(
                        ZeroRangeHopInteraction(f'transfer_{start + index}_{child}', link=link, p=rate, q=rate, b=0.0),
                    )
        leaves = tuple(
            f'nodes[{index}]' for index in range(self._get_level_start(self.n_levels, self.branches), n_nodes)
        )
        interactions += [
            ReservoirInteraction(
                'injection',
                sites=('nodes[0]',),
                inflow=self.nu * np.exp(-self.beta_ext * self.epsilon0),
                outflow=self.nu,
            ),
            ReservoirInteraction('dissipation', sites=leaves, outflow=self.dissipation),
        ]
        return System(
            self.label,
            elements=[nodes],
            interactions=interactions,
            space=ContinuousSpace(n_dim=2),
            backend=NumbaBackend(),
        )


class ASEPSystem(BaseSystem):
    """The asymmetric simple exclusion process on an open line, in continuous time.

    A particle hops to the empty right neighbour at rate `p` and to the empty left neighbour at rate `q`, enters the
    empty first site at rate `alpha`, and leaves the last site at rate `gamma`, the exit rate that Bertin writes `gamma`
    and others write `beta`. For `p = 1` and `q = 0` the current is `alpha (1 - alpha)` in the low-density phase `alpha
    < 1/2, gamma > alpha`, `gamma (1 - gamma)` in the high-density phase `gamma < 1/2, gamma < alpha`, and `1/4` in the
    maximal-current phase `alpha, gamma > 1/2`. The system has the occupations `lane.n`.

    `simulate()` runs to time 500 in frames 2 apart by default.

    Args:
        n_sites:
            The number of sites.

        alpha:
            The entry rate.

        gamma:
            The exit rate.

        p:
            The rate of hops to the right.

        q:
            The rate of hops to the left.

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
        - Derrida, Evans, Hakim, and Pasquier 1993
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ASEPSystem
        >>> len(ASEPSystem(n_sites=10).prepare().system_.interactions)
        3
    """

    _horizon = np.arange(251) * 2.0

    _topics = ('exclusion', 'nonequilibrium', 'phase transition', 'traffic', 'jump process')
    backend = NumbaBackend()

    def __init__(
        self,
        *,
        n_sites: int = 100,
        alpha: float = 0.3,
        gamma: float = 0.7,
        p: float = 1.0,
        q: float = 0.0,
        density: float = 0.0,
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
        self.alpha = alpha
        self.gamma = gamma
        self.p = p
        self.q = q
        self.density = density

    def _build_system(self) -> System:
        """Return the asymmetric simple exclusion process on an open line, in continuous time."""
        occupied = (check_random_state(self.random_state).random(self.n_sites) < self.density).astype(float)
        lane = Element('lane', values={'n': occupied}, space=LatticeSpace(self.n_sites, boundary='fixed'))
        interactions = [
            ExclusionHopsInteraction('hops', sites='lane', p=self.p, q=self.q),
            ReservoirInteraction('entry', sites=('lane[0]',), inflow=self.alpha, exclusion=True),
            ReservoirInteraction('exit', sites=(f'lane[{self.n_sites - 1}]',), outflow=self.gamma, exclusion=True),
        ]
        return System(self.label, elements=[lane], interactions=interactions)
