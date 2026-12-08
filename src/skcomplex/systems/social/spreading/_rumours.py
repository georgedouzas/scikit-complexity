"""Rumour systems: news that spreads by contact until spreaders lose interest."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, JumpLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class ListenersElement(Element):
    """Number of people in one state of a rumour: ignorant, spreading, or stifling.

    Args:
        label:
            The label of the element.

        n:
            The initial number of people.

    Examples:
        >>> from skcomplex.systems.social.spreading import ListenersElement
        >>> ListenersElement('spreaders', n=1).n
        1
    """

    def __init__(
        self,
        label: str,
        *,
        n: Annotated[float, NN] = 0,
    ) -> None:
        super().__init__(label)
        self.n = n


class RumourContactsInteraction(Interaction):
    """Contacts of the Maki-Thompson rumour system in a well-mixed population.

    The population has size `N`. A spreader who meets an ignorant tells the rumour at rate `spread * X * Y / N`, and a
    spreader who meets another spreader or a stifler stops spreading at rate `stifle * Y * (Y - 1 + Z) / N`.

    Args:
        label:
            The label of the interaction.

        ignorants:
            The path of the ignorants `X`.

        spreaders:
            The path of the spreaders `Y`.

        stiflers:
            The path of the stiflers `Z`.

        spread:
            The contact rate that spreads the rumour.

        stifle:
            The contact rate that stifles a spreader.

    Examples:
        >>> from skcomplex.systems.social.spreading import RumourContactsInteraction
        >>> RumourContactsInteraction('contacts', ignorants='X', spreaders='Y', stiflers='Z').spread
        1.0
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        ignorants: Role,
        spreaders: Role,
        stiflers: Role,
        spread: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        stifle: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.ignorants = ignorants
        self.spreaders = spreaders
        self.stiflers = stiflers
        self.spread = spread
        self.stifle = stifle

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the telling and stifling jumps as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        ignorants, spreaders, stiflers = context.ignorants.n, context.spreaders.n, context.stiflers.n
        total = ignorants + spreaders + stiflers
        self.laws_: list[BaseLaw] = [
            JumpLaw(context.spread * ignorants * spreaders / total, {ignorants: -1, spreaders: 1}),
            JumpLaw(
                context.stifle * spreaders * (spreaders - 1 + stiflers) / total,
                {spreaders: -1, stiflers: 1},
            ),
        ]


class MakiThompsonSystem(BaseSystem):
    """The Maki-Thompson rumour system started by one spreader.

    It leaves about 20% of people ignorant. The system has the counts `ignorants.n`, `spreaders.n`, and `stiflers.n`.

    `simulate()` runs to time 20 in frames 0.5 apart by default.

    Args:
        n_people:
            The size of the population.

        spread:
            The contact rate that spreads the rumour.

        stifle:
            The contact rate that stifles a spreader.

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
        - Maki and Thompson 1973
        - Pastor-Satorras et al. 2015

    Examples:
        >>> from skcomplex.systems.social.spreading import MakiThompsonSystem
        >>> [element.n for element in MakiThompsonSystem(n_people=100).prepare().system_.elements]
        [99, 1, 0]
    """

    _horizon = np.arange(41) * 0.5

    _topics = ('rumours', 'jump process', 'stochastic')

    def __init__(
        self,
        *,
        n_people: int = 1000,
        spread: float = 1.0,
        stifle: float = 1.0,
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
        self.n_people = n_people
        self.spread = spread
        self.stifle = stifle

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        return System(
            self.label,
            elements=[
                ListenersElement('ignorants', n=self.n_people - 1),
                ListenersElement('spreaders', n=1),
                ListenersElement('stiflers', n=0),
            ],
            interactions=[
                RumourContactsInteraction(
                    'contacts',
                    ignorants='ignorants',
                    spreaders='spreaders',
                    stiflers='stiflers',
                    spread=self.spread,
                    stifle=self.stifle,
                ),
            ],
        )
