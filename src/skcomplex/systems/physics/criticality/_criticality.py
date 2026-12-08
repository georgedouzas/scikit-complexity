"""Self-organized criticality systems.

The module covers sandpiles and forest fires.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import networkx as nx
import numpy as np

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import where
from ....core.components.spaces import BaseNeighborhood, BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ..common.avalanches import TopplingInteraction

NEAREST = Neighborhood('radius', {'radius': 1, 'metric': 'manhattan', 'center': True})
BURNING = 2
SITE_NEIGHBORHOODS: dict[str, Neighborhood] = {
    'triangular': Neighborhood('radius', {'radius': 1, 'metric': 'hexagonal', 'center': True}),
    'graph': Neighborhood('adjacency', {'center': True}),
}
MANNA_THRESHOLD = 2
FOREST_BOUNDARIES = ('periodic', 'fixed', 'reflecting')
SANDPILE_NEIGHBORS = ('fixed', 'random')


class ForestElement(Element):
    """Sites of the Drossel-Schwabl forest fire.

    Every site is empty at 0, a tree at 1, or burning at 2.

    A `FireInteraction` grows trees on empty sites, sets them on fire from a burning neighbour or from lightning, and
    empties burning sites.

    Args:
        label:
            The label of the site or the lattice of sites.

        cover:
            The initial cover, 0, 1, or 2, or one cover per site.

        space:
            The lattice or network of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.criticality import ForestElement
        >>> ForestElement('site', cover=1.0).cover
        1.0
    """

    def __init__(self, label: str, *, cover: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.cover = cover


class AvalancheInteraction(TopplingInteraction):
    """Slowly driven sandpile.

    Every step drops one grain on a random site, and the full sites topple in avalanches.

    A site that holds `threshold` grains topples. In the relaxation `'redistribute'` it sends one grain to each of its
    neighbours, as in the Bak-Tang-Wiesenfeld sandpile, and in the relaxation `'random'` every grain goes to a neighbour
    drawn at random, as in the Manna sandpile. Grains that topple over a fixed edge leave the pile, and every avalanche
    is recorded as an event under the label of the interaction.

    Args:
        label:
            The label of the interaction and of its avalanche events.

        target:
            The path of the lattice group of sites.

        state:
            The name of the state that holds the grains.

        threshold:
            The number of grains at which a site topples.

        relaxation:
            `'redistribute'` or `'random'`.

        neighbors:
            `'fixed'` for the neighbours of the lattice, or `'random'` for sites drawn afresh at every toppling.

        conservation:
            The probability that a grain sent to a random site stays in the pile, unused with fixed neighbours.

    Examples:
        >>> from skcomplex.systems.physics.criticality import AvalancheInteraction
        >>> AvalancheInteraction('avalanche', target='pile', threshold=2, relaxation='random').share
        1
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'height',
        threshold: int = 4,
        relaxation: str = 'redistribute',
        neighbors: str = 'fixed',
        conservation: float = 1.0,
    ) -> None:
        super().__init__(
            label,
            target=target,
            state=state,
            threshold=threshold,
            share=1,
            relaxation=relaxation,
            drive=self._drop_grain,
            neighbors=neighbors,
            conservation=conservation,
        )

    @staticmethod
    def _drop_grain(heights: Array, *, random: np.random.Generator, **kwargs: object) -> Array:
        """Return the heights with one grain added on a random site."""
        following = heights.copy()
        following[tuple(random.integers(size) for size in heights.shape)] += 1
        return following


class FireInteraction(Interaction):
    """Stochastic rule of the Drossel-Schwabl forest fire.

    The cover is 0 for empty, 1 for a tree, and 2 for burning.

    Every step a tree catches fire from a burning neighbour or from lightning with the probability `lightning`, a
    burning site becomes empty, and a tree grows on an empty site with the probability `growth`.
    The rule, labelled `fire`, records every fire as a `fire` event, the burning sites connected in space and time.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the lattice or network of sites.

        growth:
            The probability that a tree grows on an empty site per step, fixed during a run.

        lightning:
            The probability that lightning strikes a tree per step, fixed during a run.

        neighborhood:
            The neighbours a fire spreads to, the von Neumann neighbourhood of a square lattice, the six neighbours of
            a triangular lattice, or the neighbours of a node, each with the site itself.

    Raises:
        ValidationError:
            A probability is outside `[0, 1]`.

    Examples:
        >>> from skcomplex.systems.physics.criticality import FireInteraction
        >>> FireInteraction('fire', target='forest').neighborhood.kind_params['metric']
        'manhattan'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        growth: float = 0.05,
        lightning: float = 0.0001,
        neighborhood: BaseNeighborhood = NEAREST,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.growth = growth
        self.lightning = lightning
        self.neighborhood = neighborhood

    def _check(self) -> None:
        """Raise an error for a probability outside the unit interval.

        Raises:
            ValidationError:
                The growth or the lightning is outside `[0, 1]`, named in the message.
        """
        super()._check()
        for name, value in (('growth', self.growth), ('lightning', self.lightning)):
            if not 0 <= value <= 1:
                error_msg = f'The {name} of {self._get_owner()} is {value!r}. Give a probability in [0, 1].'
                raise ValidationError(error_msg)

    def _burn(self, cover: Array, *around: Array, random: Array, **kwargs: object) -> Array:
        """Return the covers after trees catch fire, fires burn out, and trees grow."""
        burning = np.any(np.stack(around) == BURNING, axis=0) if around else np.zeros(np.shape(cover), dtype=bool)
        ignites = burning | (random < self.lightning)
        tree = np.where(ignites, float(BURNING), 1.0)
        empty = np.where(random < self.growth, 1.0, 0.0)
        return np.where(cover == BURNING, 0.0, np.where(cover == 1, tree, empty))

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the covers of the target.

        Args:
            context:
                The namespace of the target and the time `t`.
        """
        super()._prepare(context)
        cover = context.target.cover
        self.laws_ = [
            UpdateLaw(
                cover,
                self._burn,
                neighborhood=self.neighborhood,
                stochastic=True,
                activity=where(cover == BURNING, 1, 0),
                label='fire',
            ),
        ]


class SandpileSystem(BaseSystem):
    """The Bak-Tang-Wiesenfeld sandpile on a lattice with open edges.

    The pile starts from random stable heights.

    Its avalanches are recorded as `avalanche` events with their sizes, the number of topplings, their durations, their
    areas, and their profiles, the toppling sites of every round. With `neighbors='random'` a toppling site sends each
    of its four grains to a site drawn uniformly among all sites at every toppling, and the grain stays in the pile
    with the probability `conservation` and leaves it otherwise, the mean-field sandpile R2-MF of Jensen. Without the
    loss a pile with random neighbours has no edge to lose grains through, so it never stabilises. The system has the
    heights `pile.height`.

    `simulate()` runs to time 20000 in frames 100 apart by default.

    Args:
        shape:
            The number of rows and columns.

        neighbors:
            `'fixed'` for the four neighbours of the lattice, or `'random'` for sites drawn afresh at every toppling.

        conservation:
            The probability that a grain sent to a random site stays in the pile, in `(0, 1)`, unused with fixed
            neighbours.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial heights.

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

    Raises:
        ValidationError:
            The neighbours are unknown, or random neighbours have a conservation outside `(0, 1)`.

    References:
        - Bak, Tang, and Wiesenfeld 1987
        - Charbonneau 2017

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.physics.criticality import SandpileSystem
        >>> trajectory = SandpileSystem(shape=(10, 10), random_state=0).prepare().simulate(horizon=np.arange(3.0))
        >>> trajectory.get_values('pile.height').shape
        (3, 100)
        >>> mean_field = SandpileSystem(shape=(10, 10), neighbors='random', random_state=0).prepare()
        >>> bool((mean_field.simulate(horizon=np.arange(2) * 200.0).get_lattice('pile.height') < 4).all())
        True
    """

    _horizon = np.arange(201) * 100.0

    _topics = ('lattice', 'avalanches', 'power law')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (50, 50),
        neighbors: str = 'fixed',
        conservation: float = 0.99,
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
        self.neighbors = neighbors
        self.conservation = conservation

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The neighbours are unknown, or random neighbours have a conservation outside `(0, 1)`.
        """
        super()._check()
        if self.neighbors not in SANDPILE_NEIGHBORS:
            error_msg = (
                f'The neighbors of {self._get_owner()} are {self.neighbors!r}. Use one of '
                f'{", ".join(SANDPILE_NEIGHBORS)}.'
            )
            raise ValidationError(error_msg)
        if self.neighbors == 'random' and not 0 < self.conservation < 1:
            error_msg = (
                f'The conservation of {self._get_owner()} is {self.conservation!r}, the probability to keep grains '
                'sent to random neighbours. A pile with no loss never stabilises, so give a conservation in (0, 1), '
                'such as 0.99.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the Bak-Tang-Wiesenfeld sandpile, which starts from random stable heights."""
        heights = check_random_state(self.random_state).integers(0, 4, size=tuple(self.shape)).astype(float)
        space = LatticeSpace(tuple(self.shape), boundary='fixed')
        return System(
            self.label,
            elements=[Element('pile', values={'height': heights.ravel()}, space=space)],
            interactions=[
                AvalancheInteraction(
                    'avalanche',
                    target='pile',
                    neighbors=self.neighbors,
                    conservation=self.conservation if self.neighbors == 'random' else 1.0,
                ),
            ],
        )


class MannaSandpileSystem(BaseSystem):
    """The Manna sandpile.

    It is a stochastic sandpile of another universality class than Bak-Tang-Wiesenfeld.

    The pile starts from random stable heights of 0 or 1 grain, and its avalanches are recorded as `avalanche` events
    with their sizes, durations, and areas. The system has the heights `pile.height`.

    `simulate()` runs to time 10000 in frames 50 apart by default.

    Args:
        shape:
            The number of rows and columns.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial heights.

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
        - Manna 1991
        - Jensen 2023

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.physics.criticality import MannaSandpileSystem
        >>> trajectory = MannaSandpileSystem(shape=(10, 10), random_state=0).prepare().simulate(horizon=np.arange(3.0))
        >>> trajectory.get_values('pile.height').shape
        (3, 100)
    """

    _horizon = np.arange(201) * 50.0

    _topics = ('lattice', 'avalanches', 'power law', 'stochastic')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (32, 32),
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

    def _build_system(self) -> System:
        """Return the Manna sandpile, a stochastic sandpile of another universality class than Bak-Tang-Wiesenfeld."""
        heights = (
            check_random_state(self.random_state).integers(0, MANNA_THRESHOLD, size=tuple(self.shape)).astype(float)
        )
        space = LatticeSpace(tuple(self.shape), boundary='fixed')
        return System(
            self.label,
            elements=[Element('pile', values={'height': heights.ravel()}, space=space)],
            interactions=[
                AvalancheInteraction('avalanche', target='pile', threshold=MANNA_THRESHOLD, relaxation='random'),
            ],
        )


class ForestFireSystem(BaseSystem):
    """The Drossel-Schwabl forest fire.

    Slow growth and rare lightning give fires of every size.

    Every fire is recorded as a `fire` event, the burning sites connected in space and time, with its size, the number
    of trees that burn, its duration, its area, and its profile, the burning sites of every step. Two fires that touch
    are one fire, the usual cluster of burning sites of a forest fire model, and a fire still burning when the run ends
    is left out. The system has the covers `forest.cover`.

    `simulate()` runs to time 500 in frames 1 apart by default.

    Args:
        shape:
            The number of rows and columns.

        boundary:
            The edges of the forest. `'periodic'` joins opposite edges, so a fire at one edge reaches the opposite edge
            in one step. `'fixed'` holds no trees beyond the edges, so no fire crosses them, and `'reflecting'` reads
            the mirror image of the forest beyond them.

        growth:
            The probability that a tree grows on an empty site per step.

        lightning:
            The probability that lightning strikes a tree per step.

        density:
            The initial fraction of sites with a tree.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial forest.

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

    Raises:
        ValidationError:
            The boundary is none of `'periodic'`, `'fixed'`, and `'reflecting'`.

    References:
        - Drossel and Schwabl 1992
        - Charbonneau 2017

    Examples:
        >>> from skcomplex.systems.physics.criticality import ForestFireSystem
        >>> ForestFireSystem(shape=(10, 10)).prepare().system_.interactions[0].growth
        0.05
        >>> trajectory = (
        ...     ForestFireSystem(shape=(32, 32), lightning=1e-3, random_state=0).prepare().simulate(horizon=100)
        ... )
        >>> {event.label for event in trajectory.events}
        {'fire'}
    """

    _horizon = np.arange(501.0)

    _topics = ('lattice', 'fire', 'stochastic', 'power law')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        boundary: str = 'periodic',
        growth: float = 0.05,
        lightning: float = 0.0001,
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
        self.shape = shape
        self.boundary = boundary
        self.growth = growth
        self.lightning = lightning
        self.density = density

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The boundary is none of `'periodic'`, `'fixed'`, and `'reflecting'`.
        """
        super()._check()
        if self.boundary not in FOREST_BOUNDARIES:
            error_msg = (
                f'The boundary of {self._get_owner()} is {self.boundary!r}. Use one of {", ".join(FOREST_BOUNDARIES)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the Drossel-Schwabl forest fire, where slow growth and rare lightning give fires of every size."""
        cover = (check_random_state(self.random_state).random(tuple(self.shape)) < self.density).astype(float)
        forest = ForestElement(
            'forest',
            cover=cover.ravel(),
            space=LatticeSpace(tuple(self.shape), boundary=self.boundary),
        )
        fire = FireInteraction('fire', target='forest', growth=self.growth, lightning=self.lightning)
        return System(self.label, elements=[forest], interactions=[fire])


class HexagonalForestFireSystem(BaseSystem):
    """The Drossel-Schwabl forest fire on a hexagonal lattice or on a graph.

    The hexagonal cells form a triangular lattice, and on a graph the sites are its nodes.

    Every site of the periodic triangular lattice has six neighbours, and every node of a graph has the neighbours along
    its edges. Slow growth and rare lightning give fires of every size. Every fire is recorded as a `fire` event, the
    burning sites connected in space and time along the neighbours of the cells or the edges of the graph, whose size
    is the number of trees that burn. The system has the covers `forest.cover`.

    `simulate()` runs to time 400 in frames 2 apart by default.

    Args:
        shape:
            The number of rows and columns of the triangular lattice, unused on a graph.

        graph:
            The graph whose nodes are the sites, or `None` for the triangular lattice.

        growth:
            The probability that a tree grows on an empty site per step.

        lightning:
            The probability that lightning strikes a tree per step.

        density:
            The initial fraction of sites with a tree.

        cover:
            The initial cover of every site, 0 for empty, 1 for a tree, and 2 for burning, in lattice shape or node
            order, or `None` for random trees at the given density.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial forest.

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
        - Drossel and Schwabl 1992
        - Argun et al. 2021

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.physics.criticality import HexagonalForestFireSystem
        >>> HexagonalForestFireSystem(shape=(10, 10)).prepare().simulate(horizon=0).get_values('forest.cover').shape[1]
        100
        >>> HexagonalForestFireSystem(graph=nx.cycle_graph(12)).prepare().simulate(horizon=0).get_values(
        ...     'forest.cover'
        ... ).shape[1]
        12
    """

    _horizon = np.arange(201) * 2.0

    _topics = ('lattice', 'network', 'fire', 'stochastic', 'power law')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (80, 80),
        graph: nx.Graph | None = None,
        growth: float = 0.02,
        lightning: float = 1e-05,
        density: float = 0.5,
        cover: Sequence[float] | None = None,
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
        self.graph = graph
        self.growth = growth
        self.lightning = lightning
        self.density = density
        self.cover = cover

    def _build_system(self) -> System:
        """Return the forest fire on the cells of a triangular lattice or on the nodes of a graph."""
        space = (
            LatticeSpace(tuple(self.shape), geometry='triangular') if self.graph is None else NetworkSpace(self.graph)
        ).prepare()
        size = int(space.size_ or 0)
        initial = (
            (check_random_state(self.random_state).random(size) < self.density).astype(float)
            if self.cover is None
            else np.ravel(np.asarray(self.cover, dtype=float))
        )
        forest = ForestElement('forest', cover=initial, space=space)
        fire = FireInteraction(
            'fire',
            target='forest',
            growth=self.growth,
            lightning=self.lightning,
            neighborhood=SITE_NEIGHBORHOODS['triangular' if self.graph is None else 'graph'],
        )
        return System(self.label, elements=[forest], interactions=[fire])
