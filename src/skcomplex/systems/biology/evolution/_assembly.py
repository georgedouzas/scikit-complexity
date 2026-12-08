"""Evolution systems: assembly theory.

Assembly theory is the discovery of new objects by recursive joining of existing ones.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import shift_member
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role

MODES = ('undirected', 'directed')


class AssemblyLevelElement(Element):
    """Objects of one assembly index.

    They are discovered from the objects one assembly step below them.

    In a group ordered by assembly index, an `AssemblyDiscoveryInteraction` grows the objects of index `a + 1` as
    `dN_{a+1}/dt = k (N_a)^alpha`, Eq. (3) of Sharma et al. (2022), where the first member reads the constant pool
    `N_0` of building blocks. The selectivity `alpha = 1` reuses every object built before, and `alpha < 1` only a
    subset, the signature of selection.

    Args:
        label:
            The label of the level or of the group of levels.

        N:
            The initial number of objects.

        n_members:
            The number of levels, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.evolution import AssemblyLevelElement
        >>> AssemblyLevelElement('levels', N=0.5).N
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        N: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.N = N


class AssemblyDiscoveryInteraction(Interaction):
    """Discovery of the objects of every assembly level from the level below, `dN_{a+1}/dt = k (N_a)^alpha`.

    The rate `k` and the selectivity `alpha` are the same for every level, an `AssemblyLevelElement`, and the first
    level is discovered from the pool of building blocks `N0`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of levels, ordered by assembly index.

        N0:
            The number of building blocks below the first level.

        k:
            The rate of discovery.

        alpha:
            The selectivity of reuse.

    Examples:
        >>> from skcomplex.systems.biology.evolution import AssemblyDiscoveryInteraction
        >>> AssemblyDiscoveryInteraction('discovery', target='levels').N0
        1.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        N0: float = 1.0,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        alpha: Annotated[float, RealSet.closed(0, 1)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.N0 = N0
        self.k = k
        self.alpha = alpha

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the discovery of the objects of every level from the level below.

        Args:
            context:
                The namespace of the group of levels.
        """
        super()._prepare(context)
        levels = context.target
        below = shift_member(levels.N, -1, boundary='fixed', fill=self.N0)
        self.laws_: list[BaseLaw] = [RateLaw(levels.N, context.k * below**context.alpha)]


class PolymerView(AgentViewProtocol, Protocol):
    """View of a polymer, with its states as attributes.

    The rules of `PolymerElement` read them with checked types.
    """

    length: float
    born: float


class PolymerElement(Element):
    """Linear polymer of an assembly pool, with its length and the step it was made.

    Args:
        label:
            The label of the polymer or of the group of polymers.

        length:
            The number of monomers.

        born:
            The step at which the polymer was made.

        n_members:
            The number of polymers, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.evolution import PolymerElement
        >>> PolymerElement('polymer', length=3.0).length
        3.0
    """

    def __init__(
        self,
        label: str,
        *,
        length: Annotated[float | Array, NN] = 1.0,
        born: Annotated[float | Array, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.length = length
        self.born = born


class PolymerJoiningInteraction(Interaction):
    """Joining of two polymers of an assembly pool into a new one.

    The polymers are joined at random or by reuse of the newest polymer.

    At every step, undirected exploration joins two polymers drawn at random from the pool, and directed exploration
    joins the polymer made most recently with one drawn at random. The joined polymer, of the summed length, is added
    to the pool, and the two polymers it joins stay in it.

    Args:
        label:
            The label of the interaction.

        polymers:
            The path of the variable group of polymers.

        mode:
            `'undirected'` or `'directed'`.

    Raises:
        ValidationError:
            The mode is unknown.

    Examples:
        >>> from skcomplex.systems.biology.evolution import PolymerJoiningInteraction
        >>> PolymerJoiningInteraction('joining', polymers='pool', mode='directed').mode
        'directed'
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, polymers: Role, mode: str = 'undirected') -> None:
        super().__init__(label)
        self.polymers = polymers
        self.mode = mode

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The mode is unknown.
        """
        super()._check()
        if self.mode not in MODES:
            error_msg = f'The mode must be one of {", ".join(MODES)}, not {self.mode!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the joining, a rule of the whole system.

        Args:
            context:
                The namespace of the system.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._join)]

    def _join(self, system: SystemView) -> None:
        """Join two polymers and add the product to the pool.

        Args:
            system:
                The system.
        """
        pool = cast(list[PolymerView], system.get_agents(self.polymers))
        partner = pool[int(system.random_state.integers(len(pool)))]
        if self.mode == 'directed':
            first = max(pool, key=lambda polymer: polymer.born)
        else:
            first = pool[int(system.random_state.integers(len(pool)))]
        born = max(polymer.born for polymer in pool) + 1
        system.create(self.polymers, length=first.length + partner.length, born=born)


class AssemblyGrowthSystem(BaseSystem):
    """The numbers of objects at successive assembly indices.

    Each level is discovered from the level below.

    The objects of assembly index `a + 1` grow as `dN_{a+1}/dt = k (N_a)^alpha` from a constant pool of building blocks.
    Without selection, `alpha = 1`, every object built before is reused and `N_a(t) = (k t)^a / a!`, the exponential
    expansion of the assembly possible. Selection, `alpha < 1`, reuses only a subset, so the discovery of new objects
    slows down and the deeper levels fill far later. The system has the numbers `levels.N` of the group `levels`,
    ordered by assembly index from 1.

    `simulate()` runs to time 10 in frames 0.1 apart by default.

    Args:
        levels:
            The number of assembly indices above the building blocks.

        k:
            The rate of discovery.

        alpha:
            The selectivity of reuse, 1 for no selection.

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
        - Sharma et al. 2023

    Examples:
        >>> from skcomplex.systems.biology.evolution import AssemblyGrowthSystem
        >>> AssemblyGrowthSystem(levels=5).prepare().system_.elements[0].n_members
        5
    """

    _horizon = np.arange(101) * 0.1

    _topics = ('assembly theory', 'selection', 'open-ended evolution', 'ode')

    def __init__(
        self,
        *,
        levels: int = 10,
        k: float = 1.0,
        alpha: float = 1.0,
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
        self.levels = levels
        self.k = k
        self.alpha = alpha

    def _build_system(self) -> System:
        """Return the system of the numbers of objects at successive assembly indices."""
        group = AssemblyLevelElement('levels', n_members=self.levels)
        discovery = AssemblyDiscoveryInteraction('discovery', target='levels', k=self.k, alpha=self.alpha)
        return System(self.label, elements=[group], interactions=[discovery])


class PolymerAssemblyPoolSystem(BaseSystem):
    """An assembly pool of linear polymers grown from one monomer.

    The pool grows by joining pairs of its polymers.

    Undirected exploration joins two random polymers of the pool, and directed exploration, a model of selection, joins
    the newest polymer with a random one. Undirected joining fills the pool with many short polymers, while directed
    joining builds ever longer chains, of a higher assembly index, about the base 2 logarithm of the length. The system
    has the lengths `pool.length` of the variable group `pool`.

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

    Args:
        mode:
            `'undirected'` or `'directed'`.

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
        - Sharma et al. 2023

    Examples:
        >>> from skcomplex.systems.biology.evolution import PolymerAssemblyPoolSystem
        >>> PolymerAssemblyPoolSystem(mode='directed').prepare().system_.interactions[0].mode
        'directed'
    """

    _horizon = 200

    _topics = ('assembly theory', 'selection', 'polymers', 'agents')

    def __init__(
        self,
        *,
        mode: str = 'undirected',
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
        self.mode = mode

    def _build_system(self) -> System:
        """Return an assembly pool of linear polymers grown from one monomer."""
        pool = PolymerElement('pool', n_members=1)
        return System(
            self.label,
            elements=[pool],
            interactions=[PolymerJoiningInteraction('joining', polymers='pool', mode=self.mode)],
        )
