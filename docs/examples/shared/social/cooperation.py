"""The components that several gallery scripts of social cooperation share.

They cover the contributors of public goods games, the spatial prisoner's dilemma that the public goods game extends,
and the selection between groups that the two-level replicator and the trimorphic model of multilevel selection extend.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, oo, tanh
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.social.kinetics import ActivityDensityElement
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.laws.utils import coordinate, divergence, integral_transform, integration_variable
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood, PhaseSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Pair, Role, check_random_state


class ContributorElement(Element):
    """Player of the spatial public goods game, with its payoff.

    It is a cooperator at 1 and a defector at 0. The play is a `PublicGoodsInteraction` of the lattice or a
    `HyperedgeGoodsInteraction` of a hypergraph, and the imitation an `ImitationInteraction` that reads the payoffs of
    the same step, which `PublicGoodsGameSystem` and `HypergraphPublicGoodsSystem` add. The play holds the synergy and
    the imitation the intensity of its choice, the inverse of the noise.

    Args:
        label:
            The label of the player or the lattice group.

        strategy:
            The initial strategy, 1 or 0.

        payoff:
            The payoff of the last play, the sum of the shares of its groups minus its contributions.

        space:
            The lattice or network with one player per site, or `None` for one player.
    """

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        payoff: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.strategy = strategy
        self.payoff = payoff


NONLINEAR_PAIRWISE_GROUP_CONFLICT_SOLVER = RungeKuttaSolver(dt=0.01)


PAIRWISE_VICTORIES = ('fermi', 'local', 'tullock')


SIMPLEX_SAMPLES = 401


type Fraction = Expression | npt.NDArray[np.float64]


class SelectionDriftInteraction(Interaction):
    """Selection drift `du/dt + divergence(a u) = source(ns)` of a density `u` over a trait.

    Evolutionary game theory names it the selection within groups, the drift of a density of traits by selection.
    The drift field is `a(ns)`. The flux of the conservation law is the drift times the state, written in conservative
    form, so the total of the state on a periodic field stays constant and, on a spectral field, the dealiasing of
    products applies to it. The drift is one expression for a field of one dimension, or one per dimension, of the
    states and parameters of the field, and may read other states than the one it carries, such as the flow of a fluid
    derived from a streamfunction, or the drift of a probability density in a Fokker-Planck equation. Its laws are
    `DynamicLaw(target=u, rate=-divergence(flux))` and, with a source, `DynamicLaw(target=u, rate=source)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field whose state is carried.

        state:
            The name of the carried state of the field.

        drift:
            A function of the namespace that returns the drift, or one drift per dimension.

        source:
            A function of the namespace that returns the source, or `None` for none.

    Raises:
        ValidationError:
            The state is not a name, or a function is not callable.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'u',
        drift: Callable[[SimpleNamespace], object] | None = None,
        source: Callable[[SimpleNamespace], object] | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.drift = drift
        self.source = source

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The state is not a name, or the drift or the source is not callable.
        """
        super()._check()
        if not isinstance(self.state, str):
            error_msg = f'The state of {self.label!r} is {self.state!r}. Give the name of a state of the field.'
            raise ValidationError(error_msg)
        if not callable(self.drift) or (self.source is not None and not callable(self.source)):
            error_msg = f'The drift and the source of {self.label!r} are functions of the namespace.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the divergence of the flux and of the source, after checking the functions.

        Args:
            context:
                The namespace of the field.
        """
        super()._prepare(context)
        state = getattr(context.target, self.state)
        flux = self._get_flux(context)
        components = list(flux) if isinstance(flux, list) else [flux]
        self.laws_ = [DynamicLaw(target=state, rate=-divergence(components))]
        if self.source is not None:
            self.laws_.append(DynamicLaw(target=state, rate=self.source(context)))

    def _get_flux(self, namespace: SimpleNamespace) -> object:
        """Return the flux `a u`, one component per component of the drift.

        Args:
            namespace:
                The namespace of the symbols the flux can use, with the namespace of the field.

        Returns:
            flux:
                The flux, one expression or one per dimension.
        """
        state = getattr(namespace.target, self.state)
        drift = self.drift(namespace) if callable(self.drift) else None
        if isinstance(drift, FreeModuleElement | list | tuple):
            return [SR(component) * state for component in drift]
        return SR(drift) * state


class NonlinearPairwiseGroupConflictSystem(BaseSystem):
    """The density of groups of defectors and altruistic punishers.

    The groups are under pairwise group conflict. The density `f(z)` of groups with a fraction `z` of punishers is
    advected by the replicator dynamics within groups, `z (1 - z) (pi_P - pi_D)`, and groups win pairwise conflicts,
    copying themselves over the loser, at the rate `group_strength f(z) int (rho(z, u) - rho(u, z)) f(u) du`. The
    victory probability `rho` is not additively separable: the group Fermi rule `(1 + tanh(s (G(z) - G(u)))) / 2`
    (`'fermi'`), the local rule normalized by the payoffs of both groups (`'local'`), or the Tullock contest function of
    the payoffs above their minimum with the exponent `1 / a` (`'tullock'`), where `G(z)` is the average payoff of a
    group (Cooney 2024, arXiv 2405.18419 §3.1 and §6). The density starts uniform, and the integral against the
    two-point kernel `rho(z, u) - rho(u, z)` keeps its total at one.

    The system has the density `groups.x`.

    Args:
        n_cells:
            The number of cells of the axis of the fraction of punishers.

        victory:
            The victory probability, `'fermi'`, `'local'`, or `'tullock'`.

        group_strength:
            The relative strength `lambda` of between-group conflict.

        benefit:
            The benefit `b` of the donation game.

        cost:
            The cost `c` of cooperating.

        punishment:
            The punishment `p` of a defector by every punisher it meets.

        interaction_cost:
            The cost `k` a punisher pays per defector it meets.

        fixed_cost:
            The fixed cost `q` of being able to punish.

        sensitivity:
            The sensitivity `s` of the Fermi rule.

        exponent:
            The exponent `a` of the Tullock contest function.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The victory probability is unknown.

    References:
        - Cooney 2024
    """

    _topics = ('field', 'multilevel selection', 'punishment', 'integral operator', 'pde')

    @staticmethod
    def _get_pairwise_payoff(z: Fraction, payoffs: tuple[float, ...]) -> Fraction:
        """Return the average payoff `G(z)` of a group of punishers `z` and defectors.

        It follows equation 2.11.
        """
        benefit, cost, punishment, interaction, fixed = payoffs
        return (benefit - cost - fixed - punishment - interaction) * z + (punishment + interaction) * z**2

    @staticmethod
    def _check_victory(owner: str, victory: str, victories: tuple[str, ...]) -> None:
        """Raise an error for a victory probability of a system that is not one of the given ones."""
        if victory not in victories:
            error_msg = f'{owner} has no victory probability {victory!r}. Use one of {", ".join(victories)}.'
            raise ValidationError(error_msg)

    def __init__(
        self,
        *,
        n_cells: int = 100,
        victory: str = 'fermi',
        group_strength: float = 2.0,
        benefit: float = 2.0,
        cost: float = 1.0,
        punishment: float = 0.5,
        interaction_cost: float = 0.1,
        fixed_cost: float = 0.0,
        sensitivity: float = 2.0,
        exponent: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = NONLINEAR_PAIRWISE_GROUP_CONFLICT_SOLVER,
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
        self.n_cells = n_cells
        self.victory = victory
        self.group_strength = group_strength
        self.benefit = benefit
        self.cost = cost
        self.punishment = punishment
        self.interaction_cost = interaction_cost
        self.fixed_cost = fixed_cost
        self.sensitivity = sensitivity
        self.exponent = exponent

    @staticmethod
    def _get_pairwise_victory(
        first: Expression,
        second: Expression,
        payoffs: tuple[float, ...],
        *,
        victory: str,
        sensitivity: float,
        exponent: float,
    ) -> Expression:
        """Return the probability that a group of punishers defeats another.

        The groups are `first` and `second`. It follows equations 3.12 to 3.14.
        """
        own, other = (
            NonlinearPairwiseGroupConflictSystem._get_pairwise_payoff(item, payoffs) for item in (first, second)
        )
        if victory == 'fermi':
            return (1 + tanh(sensitivity * (own - other))) / 2
        if victory == 'local':
            return (1 + (own - other) / (abs(own) + abs(other))) / 2
        centres = np.linspace(0.0, 1.0, SIMPLEX_SAMPLES)
        lowest = float(
            np.min(
                np.asarray(NonlinearPairwiseGroupConflictSystem._get_pairwise_payoff(centres, payoffs), dtype=float),
            ),
        )
        own_share, other_share = (own - lowest) ** (1 / exponent), (other - lowest) ** (1 / exponent)
        return own_share / (own_share + other_share)

    def _check(self) -> None:
        """Raise an error for an unknown victory probability.

        Raises:
            ValidationError:
                The victory probability is not one of `PAIRWISE_VICTORIES`.
        """
        super()._check()
        NonlinearPairwiseGroupConflictSystem._check_victory(type(self).__name__, self.victory, PAIRWISE_VICTORIES)

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        payoffs = (self.benefit, self.cost, self.punishment, self.interaction_cost, self.fixed_cost)
        z, u = coordinate('z'), integration_variable('z')
        win = self._get_pairwise_victory(
            z,
            u,
            payoffs,
            victory=self.victory,
            sensitivity=self.sensitivity,
            exponent=self.exponent,
        )
        loss = self._get_pairwise_victory(
            u,
            z,
            payoffs,
            victory=self.victory,
            sensitivity=self.sensitivity,
            exponent=self.exponent,
        )
        gain = win - loss
        advantage = (self.punishment + self.interaction_cost) * z - (
            self.cost + self.fixed_cost + self.interaction_cost
        )
        position = LatticeSpace((1,), discretization='finite-volume', scheme='rusanov', scheme_params={'limiter': None})
        space = PhaseSpace(position, [('z', self.n_cells, 0.0, 1.0, False)])
        groups = ActivityDensityElement('groups', x=np.ones((1, self.n_cells)), space=space)
        within = SelectionDriftInteraction(
            'within',
            target='groups',
            state='x',
            drift=lambda _: [0, z * (1 - z) * advantage],
        )
        between = Interaction(
            'between',
            roles={'target': 'groups'},
            params={'group_strength': self.group_strength},
            laws=lambda s: [
                DynamicLaw(
                    target=s.target.x.diff(s.t),
                    rate=s.group_strength * s.target.x * integral_transform(s.target.x, gain, ('z',)),
                ),
            ],
        )
        return System(
            self.label,
            elements=[groups],
            interactions=[within, between],
        )


ORIGIN: Pair = (0, 0)


IMITATIONS = ('best', 'fermi')


MOORE: tuple[Pair, ...] = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)


SQUARE = Neighborhood('lattice', {'offsets': tuple((dx, dy) for dx in range(-2, 3) for dy in range(-2, 3))})


class PrisonerElement(Element):
    """Player of the spatial prisoner's dilemma, a cooperator at 1 and a defector at 0.

    The play and the imitation are a `PrisonersDilemmaInteraction` of the lattice, which `SpatialPrisonersDilemmaSystem`
    adds, and which holds the temptation and the noise.

    Args:
        label:
            The label of the player or the lattice group.

        strategy:
            The initial strategy, 1 or 0.

        space:
            The space with one member per site, or `None` for one member.
    """

    def __init__(
        self,
        label: str,
        *,
        strategy: Annotated[object, FiniteEnumeratedSet([0, 1])] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.strategy = strategy


class PrisonersDilemmaInteraction(Interaction):
    """Play of the weak prisoner's dilemma between neighbours.

    The play is followed by imitation of more successful neighbours. It is a stochastic local rule of the strategies
    over the 5 by 5 square around a player, a cooperator at 1 and a defector at 0. Every step each player
    plays the weak dilemma, with reward 1, temptation `temptation`, and 0 otherwise, against itself and its eight
    neighbours. It then copies the best player among them, or a random neighbour with the Fermi probability
    `1 / (1 + exp((P_own - P_other) / noise))`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the players on the lattice.

        imitation:
            `'best'` for the best neighbour, or `'fermi'` for the Fermi rule.

        temptation:
            The payoff of a defector against a cooperator.

        noise:
            The noise of the Fermi imitation.

    Raises:
        ValidationError:
            The imitation is unknown, raised by `prepare`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        imitation: str = 'best',
        temptation: Annotated[float, RealSet.closed_open(0, oo)] = 1.85,
        noise: Annotated[float, RealSet.open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.imitation = imitation
        self.temptation = temptation
        self.noise = noise

    def _check(self) -> None:
        """Raise an error for an unknown imitation.

        Raises:
            ValidationError:
                The imitation is unknown.
        """
        super()._check()
        if self.imitation not in IMITATIONS:
            error_msg = f'Unknown imitation {self.imitation!r}. Use one of {", ".join(IMITATIONS)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the play and the imitation as the law.

        Args:
            context:
                The namespace of the players.
        """
        super()._prepare(context)
        strategy = context.target.strategy
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=strategy,
                update=self._play,
                update_params={'neighborhood': SQUARE, 'stochastic': True},
                label=self.label,
            ),
        ]

    def _play(
        self,
        *values: Array,
        temptation: float | Array,
        noise: float | Array,
        random: Array,
        **kwargs: object,
    ) -> Array:
        """Return the strategies after the play and the imitation.

        Every player plays against its neighbours.
        """
        cells = dict(zip(cast(tuple[Pair, ...], SQUARE._get_setting('offsets')), values, strict=True))

        def payoff(center: Pair) -> Array:
            own = cells[center]
            around = sum(cells[PrisonersDilemmaInteraction._shift(center, offset)] for offset in (*MOORE, ORIGIN))
            return own * around + (1 - own) * around * temptation

        payoffs = [payoff(offset) for offset in MOORE]
        strategies = [cells[offset] for offset in MOORE]
        if self.imitation == 'best':
            return PrisonersDilemmaInteraction._imitate_best(cells[ORIGIN], payoff(ORIGIN), payoffs, strategies)
        return PrisonersDilemmaInteraction._imitate_fermi(
            cells[ORIGIN],
            payoff(ORIGIN),
            payoffs,
            strategies,
            noise=noise,
            random=random,
        )

    @staticmethod
    def _shift(first: Pair, second: Pair) -> Pair:
        """Return the sum of two offsets."""
        return first[0] + second[0], first[1] + second[1]

    @staticmethod
    def _imitate_fermi(
        own: Array,
        own_payoff: Array,
        payoffs: list[Array],
        strategies: list[Array],
        *,
        noise: float | Array,
        random: Array,
    ) -> Array:
        """Return the strategy of a random neighbour with the Fermi probability.

        The probability is `1 / (1 + exp((P_own - P_other) / noise))`.
        """
        count = len(payoffs)
        chosen = np.minimum((random * count).astype(int), count - 1)
        uniform = random * count - chosen
        picked = np.take_along_axis(np.stack(payoffs), chosen[None], axis=0)[0]
        strategy = np.take_along_axis(np.stack(strategies), chosen[None], axis=0)[0]
        exponent = np.clip((own_payoff - picked) / np.maximum(noise, 1e-12), -50, 50)
        return np.where(uniform < 1 / (1 + np.exp(exponent)), strategy, own)

    @staticmethod
    def _imitate_best(own: Array, own_payoff: Array, payoffs: list[Array], strategies: list[Array]) -> Array:
        """Return the strategy of the largest payoff among a player and its neighbours.

        Ties keep its own.
        """
        best, following = own_payoff.copy(), own.copy()
        for payoff, strategy in zip(payoffs, strategies, strict=True):
            following = np.where(payoff > best, strategy, following)
            best = np.maximum(best, payoff)
        return following


class SpatialPrisonersDilemmaSystem(BaseSystem):
    """The spatial prisoner's dilemma of Nowak and May.

    The imitation is of the best neighbour or by the Fermi rule. The system has the strategies `players.strategy`.

    Args:
        shape:
            The number of rows and columns of the periodic lattice.

        temptation:
            The payoff of a defector against a cooperator.

        imitation:
            `'best'` to copy the best neighbour, or `'fermi'` to copy a random neighbour with the Fermi probability.

        noise:
            The noise of the Fermi imitation.

        share:
            The share of cooperators at the start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Nowak and May 1992
        - Szabó and Fáth 2007
        - Argun et al. 2021
        - Gros 2015
    """

    _topics = ('lattice', 'games', 'cooperation', 'evolution')

    @staticmethod
    def _get_random_strategies(
        shape: Sequence[int],
        share: float,
        random_state: int | np.random.Generator | None,
    ) -> Array:
        """Return strategies that are 1, cooperation, with a probability.

        The other strategies are 0, defection.
        """
        return (check_random_state(random_state).random(tuple(shape)) < share).astype(float)

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        temptation: float = 1.85,
        imitation: str = 'best',
        noise: float = 0.1,
        share: float = 0.9,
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
        self.temptation = temptation
        self.imitation = imitation
        self.noise = noise
        self.share = share

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        players = PrisonerElement(
            'players',
            strategy=SpatialPrisonersDilemmaSystem._get_random_strategies(
                self.shape,
                self.share,
                self.random_state,
            ),
            space=LatticeSpace(tuple(self.shape)),
        )
        play = PrisonersDilemmaInteraction(
            'play',
            target='players',
            imitation=self.imitation,
            temptation=self.temptation,
            noise=self.noise,
        )
        return System(self.label, elements=[players], interactions=[play])
