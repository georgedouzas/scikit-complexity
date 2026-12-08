"""Lattice processes of statistical mechanics.

The module covers Q2R, percolation, contact process, exclusion, and aggregation.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import draw, shift_member
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state

BURNING = 2
BURNT = 3
NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})


class ContactSiteElement(Element):
    """Sites of the contact process.

    Every site is infected at 1 or healthy at 0, and `ContactInfectionInteraction` infects and heals it.

    Args:
        label:
            The label of the site or the lattice of sites.

        infected:
            The initial state, 1 for infected and 0 for healthy, or one state per site.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ContactSiteElement
        >>> ContactSiteElement('site', infected=1.0).infected
        1.0
    """

    def __init__(self, label: str, *, infected: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.infected = infected


class ContactInfectionInteraction(Interaction):
    """Infection and recovery of the contact process.

    A site infects a neighbour at the rate `rate / 4` and recovers at rate 1. One step is a time slice `tau`, in which
    an infected site recovers with probability `1 - exp(-tau)` and a healthy site is infected with probability
    `1 - exp(-rate tau f)`, where `f` is the fraction of its infected neighbours. It is an epidemic on a grid of
    villages, the spread of a plant across a field, or a rumour among neighbours.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose value is `infected`.

        rate:
            The infection rate, fixed during a run.

        tau:
            The time slice of one step, fixed during a run.

    Raises:
        ValidationError:
            The rate is negative, or the time slice is not positive.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ContactInfectionInteraction
        >>> ContactInfectionInteraction('infection', target='lattice', rate=1.5).rate
        1.5
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role, rate: float = 3.0, tau: float = 0.1) -> None:
        super().__init__(label)
        self.target = target
        self.rate = rate
        self.tau = tau

    def _check(self) -> None:
        """Raise an error for a negative rate or a time slice that is not positive.

        Raises:
            ValidationError:
                The rate or the time slice is invalid, named in the message.
        """
        super()._check()
        if not self.rate >= 0:
            error_msg = f'The rate of {self._get_owner()} is {self.rate!r}. Give a rate of at least 0.'
            raise ValidationError(error_msg)
        if not self.tau > 0:
            error_msg = f'The tau of {self._get_owner()} is {self.tau!r}. Give a positive time slice.'
            raise ValidationError(error_msg)

    def _spread(self, infected: Array, *around: Array, random: Array, **kwargs: object) -> Array:
        """Return the next infections of the contact process over a time slice `tau`."""
        share = sum(around) / len(around)
        infects = random < -np.expm1(-self.rate * self.tau * share)
        recovers = random < -np.expm1(-self.tau)
        return np.where(infected == 1, np.where(recovers, 0.0, 1.0), np.where(infects, 1.0, 0.0))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the stochastic infection and recovery of the sites.

        Args:
            context:
                The namespace of the target and the time `t`.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target.infected, self._spread, neighborhood=NEAREST, stochastic=True)]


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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ExclusionSiteElement
        >>> ExclusionSiteElement('site').occupied
        0.0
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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ParallelHopInteraction
        >>> ParallelHopInteraction('hops', target='lane', p=0.75).p
        0.75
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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import LaneEntryInteraction
        >>> LaneEntryInteraction('entry', target='lane[0]', alpha=0.4).alpha
        0.4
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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import LaneExitInteraction
        >>> LaneExitInteraction('exit', target='lane[9]', beta=0.6).beta
        0.6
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


class PercolationSiteElement(Element):
    """Sites of a percolation lattice.

    Every site is empty at 0, occupied at 1, burning at 2, or burnt at 3.

    Args:
        label:
            The label of the site or the lattice of sites.

        cover:
            The initial cover, 0, 1, 2, or 3, or one cover per site.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import PercolationSiteElement
        >>> PercolationSiteElement('site').cover
        0.0
    """

    def __init__(self, label: str, *, cover: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.cover = cover


class FireSpreadInteraction(Interaction):
    """Fire on a percolation lattice.

    Fire spreads from burning sites to their occupied neighbours and burns out in one step, so a fire lit along one
    edge burns exactly the clusters that touch that edge.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose value `cover` is 0, 1, 2, or 3.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import FireSpreadInteraction
        >>> FireSpreadInteraction('fire', target='lattice').target
        'lattice'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _burn(cover: Array, *around: Array, **kwargs: object) -> Array:
        """Return the next cover of a site.

        The site burns out, catches fire from a burning neighbour, or stays.
        """
        catches = (cover == 1) & np.any(np.stack(around) == BURNING, axis=0)
        return np.where(cover == BURNING, BURNT, np.where(catches, BURNING, cover))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the spread and the burning out of the fire.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target.cover, self._burn, neighborhood=NEAREST, label=self.label)]


class Q2RSpinElement(Element):
    """Sites of the Q2R automaton.

    Every site holds a spin and a phase that says whether the site updates in the current step.

    Args:
        label:
            The label of the site or the lattice of sites.

        spin:
            The initial spin, 1 or -1, or one spin per site.

        phase:
            The initial phase, 1 for updating and 0 for quiescent, or one phase per site.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import Q2RSpinElement
        >>> Q2RSpinElement('site').phase
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        spin: object = 1.0,
        phase: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.spin = spin
        self.phase = phase


class Q2RFlipInteraction(Interaction):
    """Flips of the Q2R automaton.

    The local rule of Q2R flips the spins of the updating sites whose neighbours sum to zero, which leaves the Ising
    energy unchanged, and swaps the phase of every site, so the two sublattices update in turn and the dynamics is
    reversible.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the sites, whose values are the spins `spin` and the phases `phase`.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import Q2RFlipInteraction
        >>> Q2RFlipInteraction('flip', target='spins').target
        'spins'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _flip_without_cost(*columns: Array, **kwargs: object) -> tuple[Array, Array]:
        """Return the spins and phases after one Q2R step.

        The step reads the spins and the phases of a centred neighbourhood.
        """
        half = len(columns) // 2
        spin, around, phase = columns[0], columns[1:half], columns[half]
        flips = (phase == 1) & (sum(around) == 0)
        return np.where(flips, -spin, spin), 1 - phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flips of the spins and the swap of the phases.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        sites = context.target
        spin_and_phase = (sites.spin, sites.phase)
        self.laws_ = [UpdateLaw(spin_and_phase, self._flip_without_cost, neighborhood=NEAREST, label=self.label)]


@runtime_checkable
class WalkerView(AgentViewProtocol, Protocol):
    """Walker of diffusion-limited aggregation as rules see it.

    The walker holds whether it belongs to the aggregate.

    Args:
        agent:
            The Mesa agent.

        stepper:
            The stepper that runs the system.
    """

    stuck: float


class WalkerElement(Element):
    """Random walkers of diffusion-limited aggregation at the cells `(x, y)`.

    A `StickingWalkInteraction` moves the walkers and sticks them to the aggregate.

    Args:
        label:
            The label of the agent or group.

        stuck:
            Whether the walker belongs to the aggregate.

        x:
            The first coordinate of the cell of the walker.

        y:
            The second coordinate of the cell of the walker.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The grid of the walkers, or `None` for none.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import WalkerElement
        >>> WalkerElement('walker').stuck
        0.0
    """

    _visual = ('agents', {'color_by': 'stuck', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        stuck: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        x: object = 0,
        y: object = 0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.stuck = stuck
        self.x = x
        self.y = y


class StickingWalkInteraction(Interaction):
    """Random walk of walkers that stick when they reach the aggregate.

    Every free walker joins the aggregate when a stuck walker is on a neighbouring cell, and otherwise steps to a
    random neighbouring cell. It is a particle of soot that joins a cluster, a metal ion that deposits on an electrode,
    or a bacterium that settles on a colony.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import StickingWalkInteraction
        >>> StickingWalkInteraction('walk', target='walkers').target
        'walkers'
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the walk of the walkers.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self._walk)]

    def _walk(self, agent: WalkerView, system: SystemView) -> None:
        """Stick next to the aggregate, or step to a random neighbouring cell.

        Args:
            agent:
                The walker.

            system:
                The system.
        """
        if agent.stuck:
            return
        if any(isinstance(other, WalkerView) and other.stuck for other in agent.get_neighbors()):
            agent.stuck = 1.0
            return
        cells = agent.get_neighbor_cells()
        agent.move_to(cells[int(system.random_state.integers(len(cells)))])


class Q2rSystem(BaseSystem):
    """The Q2R automaton.

    It is a reversible, energy-conserving Ising dynamics on a periodic lattice of even sides.

    The spins start uncorrelated with a fraction `up` of spins up, and the sites of even coordinate sum update first.
    The system has the spins `spins.spin` and phases `spins.phase`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        shape:
            The number of sites along each axis, all even.

        up:
            The probability that an initial spin is up.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial spins.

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
        - Vichniac 1984
        - Pomeau 1984
        - Lindgren 2024

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import Q2rSystem
        >>> trajectory = Q2rSystem(shape=(8,)).prepare().simulate(horizon=1)
        >>> trajectory.get_values('spins.spin').shape
        (2, 8)
    """

    _horizon = np.arange(101.0)

    _topics = ('lattice', 'cellular automaton', 'reversible', 'spins')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        up: float = 0.3,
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
        self.shape = shape
        self.up = up

    @staticmethod
    def _get_checkerboard(shape: tuple[int, ...]) -> Array:
        """Return 1 on the sites of even coordinate sum and 0 on the others."""
        return (np.indices(shape).sum(axis=0) % 2 == 0).astype(float)

    def _build_system(self) -> System:
        """Return the spins and phases of the lattice and their flips."""
        shape = tuple(self.shape)
        spins = np.where(check_random_state(self.random_state).random(shape) < self.up, 1.0, -1.0)
        sites = Q2RSpinElement(
            'spins',
            spin=spins.ravel(),
            phase=self._get_checkerboard(shape).ravel(),
            space=LatticeSpace(shape),
        )
        return System(self.label, elements=[sites], interactions=[Q2RFlipInteraction('flip', target='spins')])


class SitePercolationSystem(BaseSystem):
    """Site percolation probed by a fire lit along the top row.

    The fire spans the lattice above `p_c = 0.5927`.

    Sites are occupied with probability `p`, and the fire burns the clusters connected to the top row, one layer of
    sites per step. The system has the covers `lattice.cover`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        shape:
            The number of rows and columns.

        p:
            The occupation probability.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the occupations.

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
        - Broadbent and Hammersley 1957
        - Stauffer and Aharony 1994
        - Charbonneau 2017

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import SitePercolationSystem
        >>> trajectory = SitePercolationSystem(shape=(10, 10)).prepare().simulate(horizon=1)
        >>> trajectory.get_values('lattice.cover').shape
        (2, 100)
    """

    _horizon = np.arange(201.0)

    _topics = ('lattice', 'percolation', 'phase transition', 'fire')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        p: float = 0.6,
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
        self.shape = shape
        self.p = p

    def _build_system(self) -> System:
        """Return the occupied sites with the fire lit along the top row."""
        shape = tuple(self.shape)
        cover = (check_random_state(self.random_state).random(shape) < self.p).astype(float)
        cover[0] *= BURNING
        sites = PercolationSiteElement('lattice', cover=cover.ravel(), space=LatticeSpace(shape, boundary='fixed'))
        fire = FireSpreadInteraction('fire', target='lattice')
        return System(self.label, elements=[sites], interactions=[fire])


class ContactProcessSystem(BaseSystem):
    """The contact process on a periodic lattice.

    The process survives above a critical infection rate near 1.65.

    Below the critical rate the infection dies out and the lattice falls into the absorbing healthy state. Every step
    updates all sites at once over a time slice `tau`, so the critical rate depends on `tau`. It approaches the value
    1.64872 of the contact process in continuous time on the square lattice as `tau` shrinks. Locate it for a given
    `tau` as the rate at which the density of infected sites, started from a full lattice, decays as a power law of
    time, `t^(-0.451)` in two dimensions, while it bends down below that rate and levels off above it. Fit the
    exponents of the transition with that rate. The system has the infections `lattice.infected`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        shape:
            The number of rows and columns.

        rate:
            The infection rate.

        tau:
            The time slice of one step, which shifts the critical rate.

        infected:
            The initial fraction of infected sites.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial infections.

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
        - Harris 1974
        - Marro and Dickman 1999
        - Pastor-Satorras et al. 2015

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ContactProcessSystem
        >>> ContactProcessSystem(shape=(10, 10), rate=1.0).prepare().system_.interactions[0].rate
        1.0
    """

    _horizon = np.arange(201.0)

    _topics = ('lattice', 'stochastic', 'absorbing state', 'phase transition', 'epidemics')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        rate: float = 3.0,
        tau: float = 0.1,
        infected: float = 0.5,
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
        self.shape = shape
        self.rate = rate
        self.tau = tau
        self.infected = infected

    def _build_system(self) -> System:
        """Return the contact process on a lattice, with random infected sites at the start."""
        shape = tuple(self.shape)
        states = (check_random_state(self.random_state).random(shape) < self.infected).astype(float)
        lattice = ContactSiteElement(
            'lattice',
            infected=states.ravel(),
            space=LatticeSpace(shape),
        )
        infection = ContactInfectionInteraction('infection', target='lattice', rate=self.rate, tau=self.tau)
        return System(self.label, elements=[lattice], interactions=[infection])


class TASEPSystem(BaseSystem):
    """The totally asymmetric simple exclusion process with parallel update.

    The process runs on an open line or a ring.

    Every step all particles whose right neighbour is empty hop to it with probability `p` at once, with one draw for
    every pair of neighbouring sites. On an open line particles enter the first site with probability `alpha` and
    leave the last site with probability `beta`. On a ring at density `rho` the current is `(1 - sqrt(1 - 4 p rho (1 -
    rho))) / 2`. On an open line the entry and exit probabilities select the low-density, high-density, or
    maximal-current phase. The system has the occupations `lane.occupied`, and on an open line the expected entries
    `lane.entry` and exits `lane.exit` of every step.

    `simulate()` runs to time 500 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import TASEPSystem
        >>> [interaction.label for interaction in TASEPSystem(n_sites=20).prepare().system_.interactions]
        ['hops', 'entry', 'exit']
    """

    _horizon = np.arange(501.0)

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


class DiffusionLimitedAggregationSystem(BaseSystem):
    """Diffusion-limited aggregation on a periodic grid.

    Random walkers stick to a seed at the center.

    Walkers that touch the aggregate join it, so the tips of the aggregate catch most walkers and it grows into a
    branched fractal of dimension about 1.7. The system has the agent group `walkers`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        n_walkers:
            The number of walkers, the seed included.

        shape:
            The side of the grid.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial cells of the walkers.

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
        - Witten and Sander 1981
        - Charbonneau 2017

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import DiffusionLimitedAggregationSystem
        >>> DiffusionLimitedAggregationSystem(n_walkers=10, shape=11).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(201.0)

    _topics = ('agents', 'aggregation', 'fractal', 'random walk')

    def __init__(
        self,
        *,
        n_walkers: int = 400,
        shape: int = 41,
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
        self.n_walkers = n_walkers
        self.shape = shape

    def _build_system(self) -> System:
        """Return the walkers at random cells around a seed at the center."""
        rng = check_random_state(self.random_state)
        middle = self.shape // 2
        cells = rng.integers(0, self.shape, (self.n_walkers, 2))
        cells[0] = middle
        stuck = np.zeros(self.n_walkers)
        stuck[0] = 1.0
        walkers = WalkerElement(
            'walkers',
            stuck=stuck,
            x=cells[:, 0],
            y=cells[:, 1],
            n_members=self.n_walkers,
            space=LatticeSpace((self.shape, self.shape), boundary='periodic', metric='manhattan'),
        )
        return System(
            self.label,
            elements=[walkers],
            interactions=[StickingWalkInteraction('walk', target='walkers')],
        )
