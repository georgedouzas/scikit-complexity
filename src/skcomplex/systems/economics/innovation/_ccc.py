"""Innovation systems: the co-evolving combinatorial critical model.

Its entities are produced and destroyed by pairs.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import numpy as np
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ..common.policy import PolicyRuleInteraction


class CombinatorialEntityView(AgentViewProtocol, Protocol):
    """Entity as the update sees it: whether it exists and its fitness."""

    exists: float
    fitness: float


class CombinatorialEntityElement(Element):
    """Entity of a combinatorial evolution, which exists or not.

    It is a species, a good, or a technology.

    Args:
        label:
            The label of the agent or group.

        exists:
            1 when the entity exists, 0 otherwise.

        fitness:
            The active productive minus the active destructive sets of the entity at its last update.

        n_members:
            The number of entities, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.innovation import CombinatorialEntityElement
        >>> CombinatorialEntityElement('entities', n_members=3).n_members
        3
    """

    _visual = ('agents', {'color_by': 'exists'})

    def __init__(
        self,
        label: str,
        *,
        exists: Annotated[object, RealSet.closed(0, 1)] = 0.0,
        fitness: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.exists = exists
        self.fitness = fitness


class CombinatorialUpdateInteraction(PolicyRuleInteraction[SystemView]):
    """Random sequential update of the CCC model by the sign of the fitness.

    Spontaneous flips are added. Every step every entity `i`, in random order, computes its fitness
    `f_i = sum_jk (M+_ijk - M-_ijk) sigma_j sigma_k` from the current states, exists when it is positive, disappears
    when it is negative, and keeps its state when it is zero (Eq. 5.61 of Thurner et al. 2018). Then it switches its
    state with the probability `p`.

    Args:
        label:
            The label of the update.

        phase:
            The phase the update acts in, or `None` for the default phase.

        entities:
            The path of the group of entities.

        production:
            The productive sets, triples `(i, j, k)` of the nonzero entries of `M+`.

        destruction:
            The destructive sets, triples `(i, j, k)` of the nonzero entries of `M-`.

        p:
            The probability per step that an entity switches its state spontaneously.

    Examples:
        >>> from skcomplex.systems.economics.innovation import CombinatorialUpdateInteraction
        >>> CombinatorialUpdateInteraction('update', entities='entities').label
        'update'
    """

    _draws = True

    _reports: ClassVar[tuple[str, ...]] = ('diversity', 'changes')

    def __init__(
        self,
        label: str,
        *,
        phase: str | None = None,
        entities: Role,
        production: tuple[tuple[int, int, int], ...] = (),
        destruction: tuple[tuple[int, int, int], ...] = (),
        p: Annotated[float, RealSet.closed(0, 1)] = 0.0002,
    ) -> None:
        super().__init__(label, phase=phase)
        self.entities = entities
        self.production = production
        self.destruction = destruction
        self.p = p

    @staticmethod
    def _get_sets(triples: tuple[tuple[int, int, int], ...], size: int) -> list[Array]:
        """Return the pairs `(j, k)` of the sets of every entity."""
        array = np.asarray(triples, dtype=int).reshape(-1, 3)
        return [array[array[:, 0] == entity, 1:] for entity in range(size)]

    def _act(self, system: SystemView) -> None:
        """Update every entity once in random order.

        Args:
            system:
                The system view of the update.
        """
        entities = sorted(
            cast(list[CombinatorialEntityView], system.get_agents('entities')),
            key=lambda entity: entity.id,
        )
        size, rng = len(entities), system.random_state
        states = np.array([entity.exists for entity in entities])
        before = states.copy()
        plus, minus = self._get_sets(self.production, size), self._get_sets(self.destruction, size)
        fitness = np.array([entity.fitness for entity in entities])
        flips = rng.random(size) < system.get_parameter('p')
        for entity in rng.permutation(size):
            gain = states[plus[entity][:, 0]] @ states[plus[entity][:, 1]]
            loss = states[minus[entity][:, 0]] @ states[minus[entity][:, 1]]
            fitness[entity] = gain - loss
            if fitness[entity] != 0:
                states[entity] = float(fitness[entity] > 0)
            if flips[entity]:
                states[entity] = 1 - states[entity]
        for entity, state, value in zip(entities, states, fitness, strict=True):
            entity.exists, entity.fitness = float(state), float(value)
        system.report('diversity', float(states.sum()))
        system.report('changes', float(np.sum(states != before)))


class CccModelSystem(BaseSystem):
    """The co-evolving combinatorial critical model.

    Its diversity shows punctuated equilibria. Every entity exists or not. Pairs of existing entities produce other
    entities through the production tensor `M+` and destroy them through the destruction tensor `M-`, random tensors
    with on average `r+` productive and `r-` destructive sets per entity, fixed during the run. Every step, in random
    sequential order, an entity exists when its active productive sets outnumber its active destructive ones, disappears
    in the opposite case, and keeps its state on a tie, and then switches spontaneously with a small probability `p`
    (Thurner et al. 2018, Section 5.6.4). The diversity stays nearly constant for long quasi-equilibria, whose lifetimes
    and the sizes of the changes between them have approximate power laws, and restructures in bursts. Mostly productive
    tensors fill the system, mostly destructive ones keep it nearly empty, and the punctuated regime lies in between
    without fine-tuning. The source leaves the initial state open, so every entity exists at the start with the
    probability `initial`. With the tensors of this implementation the setting `r+ = 10` and `r- = 15` of Fig. 5.14
    restructures almost every step, so the defaults take `r+ = 5` and `r- = 10`, which is punctuated.

    The system has the group `entities` and the update `update`, whose reporters are the number of existing entities
    `update.diversity` and the entities that changed state in the step `update.changes`.

    `simulate()` runs to time 1000 by default, in frames at the default spacing of its form.

    Args:
        n_entities:
            The number of entities.

        r_plus:
            The mean number of productive sets per entity.

        r_minus:
            The mean number of destructive sets per entity.

        p:
            The probability per step that an entity switches its state spontaneously.

        initial:
            The probability that an entity exists at the start.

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
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.economics.innovation import CccModelSystem
        >>> CccModelSystem(n_entities=10).prepare().system_.elements[0].n_members
        10
    """

    _horizon = 1000.0

    _topics = ('innovation', 'combinatorial evolution', 'punctuated equilibria', 'self-organized criticality', 'agents')

    def __init__(
        self,
        *,
        n_entities: int = 100,
        r_plus: float = 5.0,
        r_minus: float = 10.0,
        p: float = 0.0002,
        initial: float = 0.5,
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
        self.n_entities = n_entities
        self.r_plus = r_plus
        self.r_minus = r_minus
        self.p = p
        self.initial = initial

    @staticmethod
    def _get_random_sets(size: int, rate: float, rng: np.random.Generator) -> tuple[tuple[int, int, int], ...]:
        """Return random sets of tensor entries.

        Every entry `(i, j, k)` of the tensor is present with probability `rate / size^2`.
        """
        count = rng.binomial(size**3, min(1.0, rate / size**2))
        triples = rng.integers(size, size=(count, 3))
        return tuple((int(i), int(j), int(k)) for i, j, k in triples)

    def _build_system(self) -> System:
        """Return the system of the entities, with random productive and destructive sets, and their update."""
        rng = check_random_state(self.random_state)
        entities = CombinatorialEntityElement(
            'entities',
            exists=(rng.random(self.n_entities) < self.initial).astype(float),
            n_members=self.n_entities,
        )
        update = CombinatorialUpdateInteraction(
            'update',
            entities='entities',
            production=self._get_random_sets(self.n_entities, self.r_plus, rng),
            destruction=self._get_random_sets(self.n_entities, self.r_minus, rng),
            p=self.p,
        )
        return System(self.label, elements=[entities], interactions=[update])
