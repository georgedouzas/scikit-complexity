"""Ecology systems: cows that graze a meadow of regrowing grass."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import pairs
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state
from ...general.agents import MovementInteraction


class CowElement(Element):
    """Cow of the meadow.

    The grazing and herding interactions feed and move it every week.

    Args:
        label:
            The label of the agent or group.

        values:
            Further values by name, such as the cells `x` and `y` of the cows, or `None`.

        n_members:
            The number of cows, or `None` for one.

        space:
            The lattice of the meadow, whose axes `x` and `y` place the cows, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.ecology import CowElement
        >>> CowElement('cows', n_members=10).n_members
        10
    """

    _visual = ('agents', {'radius': 0.4})

    def __init__(
        self,
        label: str,
        *,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)


class PastureView(AgentViewProtocol, Protocol):
    """View of a patch of pasture, with its state as an attribute.

    The rules of `PastureElement` read them with checked types.
    """

    grass: float


class PastureElement(Element):
    """Patch of grass that `PastureRegrowthInteraction` regrows logistically every week.

    Args:
        label:
            The label of the agent or group.

        grass:
            The amount of grass, between 0 and 1.

        values:
            Further values by name, such as the cells `x` and `y` of the patches, or `None`.

        n_members:
            The number of patches, or `None` for one.

        space:
            The lattice of the meadow, whose axes `x` and `y` place the patches, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.ecology import PastureElement
        >>> PastureElement('pasture', grass=0.5, n_members=4).n_members
        4
    """

    _visual = ('agents', {'color_by': 'grass', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        grass: Annotated[float | Array, RealSet.closed_open(0, oo)] = 1.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.grass = grass


class PastureRegrowthInteraction(Interaction):
    """Weekly logistic regrowth of the grass of every patch of a pasture, `G' = G + g G (1 - G)`.

    Args:
        label:
            The label of the interaction.

        pasture:
            The path of the group of patches.

        growth:
            The weekly growth rate `g` of the grass.

    Examples:
        >>> from skcomplex.systems.biology.ecology import PastureRegrowthInteraction
        >>> PastureRegrowthInteraction('regrowth', pasture='pasture').pasture
        'pasture'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        pasture: Role,
        growth: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
    ) -> None:
        super().__init__(label)
        self.pasture = pasture
        self.growth = growth

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the regrowth rule of every patch.

        Args:
            context:
                The namespace of the group of patches.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.pasture, self._regrow)]

    @staticmethod
    def _regrow(agent: PastureView, system: SystemView) -> None:
        """Grow the grass by one week of logistic growth.

        Args:
            agent:
                The patch.

            system:
                The system.
        """
        agent.grass += system.get_parameter('growth') * agent.grass * (1 - agent.grass)


class GrazingInteraction(Interaction):
    """Weekly meal of every cow, a bite of the grass of the patch in its cell.

    Every patch loses the bite of the cow in its cell, or what grass is left. The pairs of patches and cows eat in
    random order.

    Args:
        label:
            The label of the interaction.

        cows:
            The path of the group of cows.

        pasture:
            The path of the group of patches.

        bite:
            The grass a cow eats in a week.

    Examples:
        >>> from skcomplex.systems.biology.ecology import GrazingInteraction
        >>> GrazingInteraction('grazing', cows='cows', pasture='pasture').pasture
        'pasture'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        cows: Role,
        pasture: Role,
        bite: Annotated[float, RealSet.closed_open(0, oo)] = 0.75,
    ) -> None:
        super().__init__(label)
        self.cows = cows
        self.pasture = pasture
        self.bite = bite

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the meal, a rule of the whole system.

        Args:
            context:
                The namespace of the system.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._feed)]

    def _feed(self, system: SystemViewProtocol) -> None:
        """Let every cow eat its bite of the grass of the patch in its cell, or what grass is left.

        Args:
            system:
                The system.
        """
        patches, cows = system.get_agents('pasture'), system.get_agents('cows')
        found = list(pairs(patches, cows, system.random_state, 'partners', candidates='cell', choice='all'))
        bite = system.get_parameter('bite')
        for index in system.random_state.permutation(len(found)):
            patch, cow = found[int(index)]
            if patch.alive and cow.alive:
                pasture = cast(PastureView, patch)
                pasture.grass -= min(pasture.grass, bite)


class HerdingInteraction(MovementInteraction):
    """Weekly move of every cow to the nearest free patch with enough grass, or death.

    The cows move in random order.

    It is a movement of the cows whose step leads every cow to the patch nearest to it that no other cow occupies and
    whose grass reaches `threshold`, and removes a cow that finds none. Every cow moves every week, the probability
    of movement fixed to 1 without a parameter.

    Args:
        label:
            The label of the interaction.

        cows:
            The path of the group of cows.

        pasture:
            The path of the group of patches.

        threshold:
            The least grass a patch needs for a cow to move there.

    Examples:
        >>> from skcomplex.systems.biology.ecology import HerdingInteraction
        >>> HerdingInteraction('herding', cows='cows', pasture='pasture').threshold
        0.9
    """

    def __init__(
        self,
        label: str,
        *,
        cows: Role,
        pasture: Role,
        threshold: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
    ) -> None:
        super().__init__(label, target=cows, step=self._herd)
        self.cows = cows
        self.pasture = pasture
        self.threshold = threshold

    def _get_role(self, role: str) -> str:
        """Return the cows as the target of the movement."""
        return 'cows' if role == 'target' else role

    @staticmethod
    def _get_cell(agent: AgentViewProtocol) -> tuple[int, ...]:
        """Return the cell of an agent as a tuple of integers."""
        location = agent.location
        if not isinstance(location, tuple):
            error_msg = (
                f'The agent is located at a {type(location).__name__}, not at the coordinates of a lattice cell.'
            )
            raise TypeError(error_msg)
        return tuple(int(item) for item in location)

    def _herd(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> tuple[int, ...] | None:
        """Return the cell of the nearest free patch with enough grass.

        It removes the cow that finds none.
        """
        patches = [cast(PastureView, patch) for patch in system.get_agents('pasture')]
        cells = [self._get_cell(patch) for patch in patches]
        index = {cell: number for number, cell in enumerate(cells)}
        occupied = np.zeros(len(cells), dtype=bool)
        occupied[
            [index[self._get_cell(cow)] for cow in system.get_agents('cows') if cow.alive and cow.id != agent.id]
        ] = True
        free = (np.asarray([patch.grass for patch in patches]) >= system.get_parameter('threshold')) & ~occupied
        if not free.any():
            agent.remove()
            return None
        distances = np.hypot(*(np.asarray(cells, dtype=float) - np.asarray(self._get_cell(agent), dtype=float)).T)
        return cells[int(np.argmin(np.where(free, distances, np.inf)))]


class MeadowCapacitySystem(BaseSystem):
    """Cows that graze a meadow for a summer of 25 weeks.

    It shows how many cows the meadow can carry.

    Every week the grass regrows logistically, each cow eats `bite` of the grass of its patch, and each cow moves to the
    nearest patch that no other cow occupies and whose grass reaches `threshold`. A cow that finds none dies. Without
    regrowth a cow grazes its first patch and 25 more over the summer, so the meadow feeds about `width * height / 26`
    cows, and regrowth raises its carrying capacity. The cows graze the patches down at the same pace, so a herd above
    the capacity runs out of grown patches all at once and dies out within a week, instead of shrinking to the capacity.
    The system has the groups `pasture` and `cows`.

    `simulate()` runs to time 25 by default, in frames at the default spacing of its form.

    Args:
        shape:
            The numbers of sites of the lattice along x and y, `(width, height)`.

        cows:
            The initial number of cows.

        growth:
            The weekly growth rate of the grass.

        bite:
            The grass a cow eats in a week.

        threshold:
            The least grass a patch needs for a cow to move there.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial cells of the cows.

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
        - Hamill and Gilbert 2016

    Examples:
        >>> from skcomplex.systems.biology.ecology import MeadowCapacitySystem
        >>> system = MeadowCapacitySystem(shape=(10, 10), cows=5, random_state=0)
        >>> [group.n_members for group in system.prepare().system_.elements]
        [100, 5]
    """

    _horizon = 25

    _topics = ('carrying capacity', 'agents', 'grid', 'grazing', 'commons')

    def __init__(
        self,
        *,
        shape: tuple[int, int] = (40, 40),
        cows: int = 80,
        growth: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        bite: Annotated[float, RealSet.closed_open(0, oo)] = 0.75,
        threshold: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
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
        self.cows = cows
        self.growth = growth
        self.bite = bite
        self.threshold = threshold

    def _build_system(self) -> System:
        """Return the system of cows that graze a summer of 25 weeks on a meadow."""
        rng = check_random_state(self.random_state)
        cells = [(column, row) for column in range(self.shape[0]) for row in range(self.shape[1])]
        picks = rng.choice(len(cells), size=self.cows, replace=False)
        space = LatticeSpace(self.shape, boundary='fixed')
        return System(
            self.label,
            elements=[
                PastureElement(
                    'pasture',
                    values={'x': [cell[0] for cell in cells], 'y': [cell[1] for cell in cells]},
                    n_members=len(cells),
                    space=space,
                ),
                CowElement(
                    'cows',
                    values={'x': [cells[int(pick)][0] for pick in picks], 'y': [cells[int(pick)][1] for pick in picks]},
                    n_members=self.cows,
                    space=space,
                ),
            ],
            interactions=[
                PastureRegrowthInteraction('regrowth', pasture='pasture', growth=self.growth),
                GrazingInteraction('grazing', cows='cows', pasture='pasture', bite=self.bite),
                HerdingInteraction('herding', cows='cows', pasture='pasture', threshold=self.threshold),
            ],
            space=space,
        )
