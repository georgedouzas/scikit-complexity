"""Oscillating and autocatalytic reactions in well-mixed reactors."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, ScipyODESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.reactions import ReactionInteraction
from ..common.kinetics import CubicAutocatalysisInteraction
from ._mass_exchange import MassExchangeInteraction

OREGONATOR_SOLVER = ScipyODESolver(method='LSODA', rtol=1e-6, atol=1e-9)


class CubicAutocatalysisElement(Element):
    """Continuously fed reactor of cubic autocatalysis.

    It holds the concentrations of the reactant `a` and the autocatalyst `b`.

    The reactions and the flows of `CubicAutocatalysisSystem` change the concentrations. The feed holds the feed rate
    `F`, which the outflow reads, and the decay holds the decay rate `k`.

    Args:
        label:
            The label of the reactor.

        a:
            The initial concentration of the reactant.

        b:
            The initial concentration of the autocatalyst.

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import CubicAutocatalysisElement
        >>> CubicAutocatalysisElement('reactor').a
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.a = a
        self.b = b


class OregonatorElement(Element):
    """Reactor of the scaled Oregonator.

    It holds the scaled concentrations of bromous acid, bromide, and the oxidized catalyst.

    The scaled concentrations follow `epsilon dx/dt = q y - x y + x (1 - x)`, `delta dy/dt = -q y - x y + f z`, and
    `dz/dt = x - z`. The reactions of `OregonatorSystem` change the concentrations, and the interaction `scales` holds
    the time scales `epsilon` and `delta` that divide the stoichiometric coefficients of `x` and `y`.

    Args:
        label:
            The label of the reactor.

        x:
            The initial scaled concentration of bromous acid.

        y:
            The initial scaled concentration of bromide.

        z:
            The initial scaled concentration of the oxidized catalyst.

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import OregonatorElement
        >>> OregonatorElement('reactor').x
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        y: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        z: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z


class OregonatorSystem(BaseSystem):
    """The scaled Oregonator of the Belousov-Zhabotinsky reaction.

    It is the reduction of the FKN mechanism of the reaction.

    The scaled concentrations of bromous acid `x`, bromide `y`, and the oxidized catalyst `z` follow
    `epsilon dx/dt = q y - x y + x (1 - x)`, `delta dy/dt = -q y - x y + f z`, and `dz/dt = x - z`. The five reactions
    of the mechanism, bromate with bromide `Y -> X` at `q y`, bromous acid with bromide `X + Y -> 0` at `x y`, the
    autocatalysis `X -> 2X + Z` at `x`, the disproportionation `2X -> 0` at `x^2`, and the reduction of the catalyst
    `Z -> f Y` at `z`, change `x` and `y` by stoichiometric coefficients scaled by `1 / epsilon` and `1 / delta`. With
    the standard parameters the reaction settles on a relaxation limit cycle, and the small `epsilon` and `delta` make
    it stiff. The concentrations are `reactor.x`, `reactor.y`, and `reactor.z`. The interaction `scales` holds
    `epsilon` and `delta`, which every reaction reads, bromate with bromide holds `q`, and the reduction holds `f`.

    `simulate()` runs to time 30 in frames 0.05 apart by default.

    Args:
        x:
            The initial scaled concentration of bromous acid.

        y:
            The initial scaled concentration of bromide.

        z:
            The initial scaled concentration of the oxidized catalyst.

        epsilon:
            The ratio of the time scales of bromous acid and the catalyst.

        delta:
            The ratio of the time scales of bromide and the catalyst.

        q:
            The ratio of rate constants that sets the lowest bromous acid concentration.

        f:
            The stoichiometric factor of bromide production from the catalyst.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Field and Noyes 1974
        - Field, Körös, and Noyes 1972
        - Tyson 1985
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import OregonatorSystem
        >>> OregonatorSystem(f=0.8).prepare().system_.get_params()['catalyst_reduction__f']
        0.8
    """

    _horizon = np.arange(601) * 0.05

    _topics = ('ode', 'oscillation', 'relaxation oscillation', 'stiff', 'Belousov-Zhabotinsky')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.1,
        z: float = 0.1,
        epsilon: float = 0.04,
        delta: float = 4e-4,
        q: float = 8e-4,
        f: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = OREGONATOR_SOLVER,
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
        self.x = x
        self.y = y
        self.z = z
        self.epsilon = epsilon
        self.delta = delta
        self.q = q
        self.f = f

    @staticmethod
    def _get_x_scale(s: SimpleNamespace) -> Expression:
        """Return the stoichiometric coefficient `1 / epsilon` of the scaled bromous acid."""
        return 1 / s.scales.epsilon

    @staticmethod
    def _get_y_scale(s: SimpleNamespace) -> Expression:
        """Return the stoichiometric coefficient `1 / delta` of the scaled bromide."""
        return 1 / s.scales.delta

    @staticmethod
    def _get_y_yield(s: SimpleNamespace) -> Expression:
        """Return the stoichiometric coefficient `f / delta` of the scaled bromide.

        It is the bromide made from the oxidized catalyst.
        """
        return s.f / s.scales.delta

    @staticmethod
    def _get_bromate_bromide(s: SimpleNamespace) -> Expression:
        """Return the propensity `q y` of the reaction of bromate with bromide."""
        return s.q * s.target.y

    @staticmethod
    def _get_bromous_bromide(s: SimpleNamespace) -> Expression:
        """Return the propensity `x y` of the reaction of bromous acid with bromide."""
        return s.target.x * s.target.y

    @staticmethod
    def _get_disproportionation(s: SimpleNamespace) -> Expression:
        """Return the propensity `x^2` of the disproportionation of bromous acid."""
        return s.target.x**2

    def _build_system(self) -> System:
        """Return the reactor and the five reactions of the Oregonator."""
        reactor = OregonatorElement('reactor', x=self.x, y=self.y, z=self.z)
        return System(
            self.label,
            elements=[reactor],
            interactions=[
                Interaction(
                    'scales',
                    roles={'target': 'reactor'},
                    params={'epsilon': self.epsilon, 'delta': self.delta},
                ),
                ReactionInteraction(
                    'bromate_bromide',
                    target='reactor',
                    reactants={'y': self._get_y_scale},
                    products={'x': self._get_x_scale},
                    propensity=self._get_bromate_bromide,
                    params={'q': self.q},
                ),
                ReactionInteraction(
                    'bromous_bromide',
                    target='reactor',
                    reactants={'x': self._get_x_scale, 'y': self._get_y_scale},
                    propensity=self._get_bromous_bromide,
                ),
                ReactionInteraction(
                    'autocatalysis',
                    target='reactor',
                    products={'x': self._get_x_scale, 'z': 1},
                    modifiers={'x': 1},
                ),
                ReactionInteraction(
                    'disproportionation',
                    target='reactor',
                    reactants={'x': self._get_x_scale},
                    propensity=self._get_disproportionation,
                ),
                ReactionInteraction(
                    'catalyst_reduction',
                    target='reactor',
                    reactants={'z': 1},
                    products={'y': self._get_y_yield},
                    params={'f': self.f},
                ),
            ],
        )


class CubicAutocatalysisSystem(BaseSystem):
    """Cubic autocatalysis `A + 2B -> 3B` with the decay `B -> C`.

    It runs in a continuously fed reactor.

    The flow through the reactor relaxes the reactant to its feed concentration 1 and washes out the autocatalyst at
    the rate `F`, so the dimensionless concentrations follow `da/dt = -a b^2 + F (1 - a)` and
    `db/dt = a b^2 - (F + k) b`. The washout state `(1, 0)` is always stable, and a reacting state coexists with it
    when `F + k < sqrt(F) / 2`. The concentrations are `reactor.a` and `reactor.b`.

    `simulate()` runs to time 500 in frames 1 apart by default.

    Args:
        a:
            The initial concentration of the reactant.

        b:
            The initial concentration of the autocatalyst.

        F:
            The feed rate, the inverse residence time.

        k:
            The decay rate of the autocatalyst.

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
        - Gray and Scott 1983
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import CubicAutocatalysisSystem
        >>> CubicAutocatalysisSystem(k=0.06).prepare().system_.get_params()['decay__k']
        0.06
    """

    _horizon = np.arange(501.0)

    _topics = ('ode', 'autocatalysis', 'bistability', 'reactor')

    def __init__(
        self,
        *,
        a: float = 0.5,
        b: float = 0.5,
        F: float = 0.04,
        k: float = 0.05,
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
        self.a = a
        self.b = b
        self.F = F
        self.k = k

    @staticmethod
    def _get_residence(s: SimpleNamespace) -> Expression:
        """Return the residence time `1 / F` of the continuously fed reactor."""
        return 1 / s.F

    @staticmethod
    def _get_outflow_residence(s: SimpleNamespace) -> Expression:
        """Return the residence time `1 / F` of the reactor, at the feed rate of the feed."""
        return 1 / s.feed.F

    def _build_system(self) -> System:
        """Return the reactor, the autocatalysis, the decay, and the flows.

        The flows run through the reactor.
        """
        return System(
            self.label,
            elements=[CubicAutocatalysisElement('reactor', a=self.a, b=self.b)],
            interactions=[
                CubicAutocatalysisInteraction('autocatalysis', target='reactor', substrate='a', autocatalyst='b'),
                ReactionInteraction('decay', target='reactor', reactants={'b': 1}, k=self.k),
                MassExchangeInteraction(
                    'feed',
                    target='reactor',
                    state='a',
                    goal=1.0,
                    time=self._get_residence,
                    params={'F': self.F},
                ),
                MassExchangeInteraction(
                    'outflow',
                    target='reactor',
                    state='b',
                    goal=0.0,
                    time=self._get_outflow_residence,
                ),
            ],
        )
