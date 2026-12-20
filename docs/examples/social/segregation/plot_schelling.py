"""
# Schelling segregation

Schelling's system of residential segregation: residents of two kinds live on a grid, and a resident moves to a
random empty cell whenever fewer than a threshold share of its neighbours are of its own kind. Even residents who
are content to be in a minority sort themselves into large homogeneous neighbourhoods, a macro pattern far more
segregated than anyone's preference.
"""

# %%
# On a 50 by 50 grid, 80 percent of the cells hold residents, half of each kind, who want at least 40 percent of their
# neighbours to be like them. The relocation holds the kind of every resident, and the drawing colours the residents by
# it, so the blueprint shows the residents after 50 steps, sorted into large patches.

import functools
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Annotated, Protocol, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet
from scipy import ndimage

from shared.checks import check_system, expect_error
from shared.general.agents import MovementInteraction
from skcomplex.core.analysis import neighbors
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state

PHASE = 'default'
EMPTY_CELL = -1.0
RULES = {
    'threshold': (),
    'big-sort': ('choices', 'moving'),
    'blocks': ('side', 'beta', 'altruism', 'slope', 'intercept'),
}
RULE_DEFAULTS = {
    'choices': 4,
    'moving': 0.1,
    'side': 5,
    'beta': 3.0,
    'altruism': 0.5,
    'slope': -4.0 / 3.0,
    'intercept': 1.0,
}


class RelocationInteraction(MovementInteraction):
    """Relocation of the Schelling system.

    Every step every resident, in random order, moves to a random empty cell when the share of its neighbours of its own
    kind is below the threshold. The relocation holds the kind of every resident, which it reads for a resident and its
    neighbours, and a drawing colours the residents by it with `color_by='relocation.kind'`. With `choices`, the Big
    Sort of Bishop's hypothesis, every resident moves with the probability `probability` whatever its neighbours, to the
    cell with the highest share of neighbours of its own kind among `choices` random empty cells, the first of them on
    ties.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of residents.

        probability:
            The probability that an unhappy resident moves in a step, or that any resident moves under the Big Sort.

        choices:
            The number of random empty cells a moving resident compares under the Big Sort, or `None` for Schelling's
            rule.

        phase:
            The phase of the step the relocation runs in, or `None` for the default phase.

        threshold:
            The smallest share of neighbours of the same kind that keeps a resident in place.

        kind:
            The kind of every resident, 0 or 1.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        probability: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        choices: int | None = None,
        phase: str | None = None,
        threshold: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        kind: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(label, target=target, probability=probability, phase=phase)
        self.choices = choices
        self.threshold = threshold
        self.kind = kind

    def _get_destination(self, agent: AgentViewProtocol, system: SystemViewProtocol, occupied: set[object]) -> object:
        """Return a random empty cell for a resident with too few similar neighbours.

        It is `None` to stay.
        """
        if not isinstance(system, SystemView):
            return None
        if self.choices is not None:
            return self._get_sorted_destination(agent, system)
        neighbors = agent.get_neighbors()
        if not neighbors:
            return None
        kinds = [system.get_parameter('kind', neighbor) for neighbor in neighbors]
        similar = kinds.count(system.get_parameter('kind', agent)) / len(neighbors)
        return system.get_random_empty_cell() if similar < system.get_parameter('threshold') else None

    def _get_sorted_destination(self, resident: AgentViewProtocol, system: SystemView) -> object:
        """Return the empty cell with the highest share of similar neighbours.

        It is chosen among random empty cells.
        """
        storage = system.storage
        if storage.get('time') != system.time:
            storage['time'] = system.time
            storage['kinds'] = {
                item.location_key: system.get_parameter('kind', item) for item in system.get_agents(self.target)
            }
        kinds = storage['kinds']
        if not isinstance(kinds, dict):
            return None
        width, height = system.dimensions or (0, 0)
        kind = system.get_parameter('kind', resident)
        best, best_share = None, -1.0
        for _ in range(int(self.choices or 0)):
            cell = system.get_random_empty_cell()
            column, row = RelocationInteraction._get_cell(cell)
            around = [
                kinds[column + dx, row + dy]
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if (dx or dy)
                and 0 <= column + dx < width
                and 0 <= row + dy < height
                and (column + dx, row + dy) in kinds
            ]
            share = sum(other == kind for other in around) / len(around) if around else 0.0
            if share > best_share:
                best, best_share = cell, share
        if best is not None:
            kinds.pop(resident.location_key, None)
            kinds[RelocationInteraction._get_cell(best)] = kind
        return best

    @staticmethod
    def _get_cell(location: object) -> tuple[int, ...]:
        """Return the coordinates of a cell as a tuple of integers."""
        if type(location) is not tuple:
            location = np.ravel(np.asarray(location))
        return tuple(int(item) for item in location)


@runtime_checkable
class DwellerView(AgentViewProtocol, Protocol):
    """View of a dweller of the stochastic Schelling system.

    Its states and parameters are attributes.
    """

    block: float


class DwellerElement(Element):
    """Dweller of the block rule of the Schelling system.

    It holds the block of its cell, whose density sets its utility.

    Args:
        label:
            The label of the agent or group.

        block:
            The index of the agent's block, which the block rule of `SchellingSystem` sets after every move.

        values:
            Further values by name, such as the cell `x` and `y` of every member.

        n_members:
            The number of members, or `None` for one.

        space:
            The grid whose axes `x` and `y` place the members, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        block: Annotated[object, NN] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.block = block


class BlockMovesInteraction(MovementInteraction):
    """Moves of the stochastic Schelling system.

    A visited agent proposes to move to a random empty cell of the grid, and stays when the cell lies in its own block.
    With block densities `rho_i` before and `rho_f'` after the move, the proposal is accepted with probability `1 / (1 +
    exp(beta * dU))`, where `dU = (1 - altruism) * (u(rho_f') - u(rho_i)) + altruism * dU_global` and `dU_global` is the
    change of `M * sum_q rho_q u(rho_q)` over the blocks of `M` cells. The densities are the counts of the block states
    of the group. Under the block rule of `SchellingSystem`, a phase of visits draws as many agents with replacement as
    there are agents every step, and a rule sets the block of an agent after its move.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of dwellers.

        width:
            The number of columns of the grid.

        height:
            The number of rows of the grid.

        side:
            The side of a square block in cells, which divides the width and the height.

        beta:
            The inverse temperature of the moves.

        altruism:
            The weight of the change of the global utility against the agent's own utility.

        slope:
            The slope `a` of the utility `a * rho + b` in the block density `rho`.

        intercept:
            The intercept `b` of the utility.

        probability:
            The probability that a visited agent proposes a move.

        phase:
            The phase of the step the moves run in, or `None` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        width: int = 20,
        height: int = 20,
        side: int = 5,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 3.0,
        altruism: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        slope: float = -4.0 / 3.0,
        intercept: float = 1.0,
        probability: float = 1.0,
        phase: str | None = None,
    ) -> None:
        super().__init__(
            label,
            target=target,
            step=self._propose,
            probability=probability,
            accept=self._accept,
            schedule='member',
            phase=phase,
        )
        self.width = width
        self.height = height
        self.side = side
        self.beta = beta
        self.altruism = altruism
        self.slope = slope
        self.intercept = intercept

    def _propose(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> object:
        """Return a random empty cell of another block than the agent's, or `None` to stay."""
        if not isinstance(agent, DwellerView) or not isinstance(system, SystemView):
            return None
        cell = system.get_random_empty_cell()
        return (
            None if BlockMovesInteraction._get_block(cell, self.side, self.width // self.side) == agent.block else cell
        )

    def _accept(self, agent: AgentViewProtocol, cell: object, system: SystemViewProtocol) -> float:
        """Return the probability `1 / (1 + exp(beta * dU))` of a move of an agent.

        The move is to a cell of another block.
        """
        if not isinstance(agent, DwellerView):
            return 0.0
        counts = system.get_composition('target', 'block')
        origin, destination = agent.block, float(
            BlockMovesInteraction._get_block(cell, self.side, self.width // self.side),
        )
        cells = self.side**2
        before = (counts.get(origin, 0) / cells, counts.get(destination, 0) / cells)
        after = (before[0] + -1 / cells, before[1] + 1 / cells)
        slope, intercept = self.slope, self.intercept
        own = slope * (after[1] - before[0])
        total = cells * (
            BlockMovesInteraction._get_global_utility(after, slope, intercept)
            - BlockMovesInteraction._get_global_utility(before, slope, intercept)
        )
        change = (1 - self.altruism) * own + self.altruism * total
        return float(1 / (1 + np.exp(min(max(self.beta * change, -50.0), 50.0))))

    @staticmethod
    def _get_global_utility(densities: tuple[float, float], slope: float, intercept: float) -> float:
        """Return the sum of `rho * u(rho)` over the densities of two blocks."""
        return densities[0] * (slope * densities[0] + intercept) + densities[1] * (slope * densities[1] + intercept)

    def _get_block_of(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return the index of the block that holds the cell of an agent."""
        return float(BlockMovesInteraction._get_block(agent.location, self.side, self.width // self.side))

    def _set_block(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Set the block of an agent to the block that holds its cell."""
        if isinstance(agent, DwellerView):
            agent.block = self._get_block_of(agent, system)

    @staticmethod
    def _get_block(location: object, side: int, columns: int) -> int:
        """Return the index of the block that holds a cell."""
        column, row = RelocationInteraction._get_cell(location)
        return (row // side) * columns + column // side


class SchellingSystem(BaseSystem):
    """A Schelling segregation system on a grid with at most one resident per cell.

    The rule `'threshold'` is Schelling's: every step every resident whose share of neighbours of its own kind is below
    the threshold moves to a random empty cell. The rule `'big-sort'`, Downey's Exercise 9-1 after Bishop's hypothesis,
    makes residents move for any reason, a share `moving` of them every step, and choose among `choices` random empty
    cells the one with the highest share of neighbours of its own kind, so the threshold plays no part. Both have the
    group `residents` of two kinds, whose kinds the interaction `relocation` holds. The rule `'blocks'`, the stochastic
    model of Grauwin et al., splits the grid into square blocks of side `side` and makes dwellers of one kind move to a
    random empty cell of another block with the probability `1 / (1 + exp(beta * dU))`, where `dU` weighs the change of
    their utility `slope * rho + intercept` in the block density `rho` against the change of the global utility by
    `altruism`. It segregates above `beta = 2` and has the group `dwellers`, whose state `block` holds the block of
    every dweller.

    Under the rules `'threshold'` and `'big-sort'` every run records two segregation indices beside the observables
    given: `like_share`, the mean over the residents with a neighbour of the share of their Moore neighbours within the
    grid that are of their kind, near `minority^2 + (1 - minority)^2` for a random start and near 1 when segregated,
    as `neighbors(kind='like-share')` gives it for the grid of kinds with fixed edges, and `largest_cluster`, the share
    of the residents in the largest cluster of one kind connected through Moore neighbours.

    Args:
        shape:
            The number of columns and rows, multiples of the block side under the rule `'blocks'`.

        density:
            The share of cells with a resident.

        minority:
            The share of residents of kind 1, read by the rules `'threshold'` and `'big-sort'`.

        threshold:
            The smallest share of similar neighbours that keeps a resident in place, read by the rule `'threshold'`.

        rule:
            `'threshold'`, `'big-sort'` or `'blocks'`, the rule of the moves.

        rule_params:
            The settings of the rule, or `None` for its defaults: `choices`, the number of random empty cells a moving
            resident compares, 4 by default, and `moving`, the probability that a resident moves in a step, 0.1 by
            default, for `'big-sort'`, and `side`, the side of a block in cells, 5, `beta`, the inverse temperature of
            the moves, 3.0, `altruism`, the weight of the change of the global utility, 0.5, `slope`, -4/3, and
            `intercept`, 1.0, of the utility, for `'blocks'`.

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

    Raises:
        ValidationError:
            The rule is unknown, its settings hold an unknown key, a share lies outside `[0, 1]`, or the blocks do not
            tile the grid.

    References:
        - Schelling 1971
        - Downey 2018
        - Grauwin et al. 2009
        - Jensen 2023
    """

    _topics = ('segregation', 'agents', 'grid', 'stochastic')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (20, 20),
        density: float = 0.8,
        minority: float = 0.3,
        threshold: float = 0.5,
        rule: str = 'threshold',
        rule_params: Mapping[str, float] | None = None,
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
        self.density = density
        self.minority = minority
        self.threshold = threshold
        self.rule = rule
        self.rule_params = rule_params

    def _check(self) -> None:
        """Raise an error for an unknown rule or setting, a share out of range, or blocks that do not tile the grid.

        Raises:
            ValidationError:
                The rule is unknown, its settings hold an unknown key, a share lies outside `[0, 1]`, or the side of
                the blocks does not divide the shape.
        """
        super()._check()
        name = type(self).__name__
        if self.rule not in RULES:
            error_msg = f'Unknown rule {self.rule!r} of {name}. Use one of {", ".join(RULES)}.'
            raise ValidationError(error_msg)
        unknown = sorted(set(self.rule_params or {}) - set(RULES[self.rule]))
        if unknown:
            error_msg = (
                f'The rule_params of {name} hold the unknown key {unknown[0]!r} of the rule {self.rule!r}. '
                f'Use {", ".join(RULES[self.rule]) or "none"}.'
            )
            raise ValidationError(error_msg)
        shares = (('density', self.density), ('minority', self.minority), ('threshold', self.threshold))
        for parameter, value in shares:
            if not 0 <= value <= 1:
                error_msg = f'The {parameter} of {name} must lie in [0, 1], not {value!r}.'
                raise ValidationError(error_msg)
        side = int(self._get_rule_params()['side'])
        if self.rule == 'blocks' and any(int(length) % side for length in self.shape):
            error_msg = f'The side {side} of the blocks of {name} must divide the shape {tuple(self.shape)}.'
            raise ValidationError(error_msg)

    def _get_rule_params(self) -> dict[str, float]:
        """Return the settings of the rule, with the defaults of those not given."""
        return {**RULE_DEFAULTS, **(self.rule_params or {})}

    @staticmethod
    def _get_grid(residents: npt.ArrayLike, *, kinds: npt.NDArray[np.float64], shape: tuple[int, int]) -> np.ndarray:
        """Return the grid of the kinds of the residents at their cells, `EMPTY_CELL` for empty cells."""
        grid = np.full(shape, EMPTY_CELL)
        views = np.asarray(residents, dtype=object).ravel()
        if views.size:
            cells = np.array([resident.location for resident in views], dtype=int).reshape(views.size, -1)
            grid[cells[:, 0], cells[:, 1]] = kinds[[resident.member for resident in views]]
        return grid

    @staticmethod
    def _get_like_share(
        residents: npt.ArrayLike,
        *,
        kinds: npt.NDArray[np.float64],
        shape: tuple[int, int],
    ) -> float:
        """Return the mean share of like Moore neighbours within the grid over the residents with a neighbour."""
        grid = SchellingSystem._get_grid(residents, kinds=kinds, shape=shape)
        settings = {'empty': EMPTY_CELL, 'diagonal': True, 'periodic': False}
        share = neighbors(grid, kind='like-share', kind_params=settings).share
        return 0.0 if share is None else float(share[0])

    @staticmethod
    def _get_largest_cluster(
        residents: npt.ArrayLike,
        *,
        kinds: npt.NDArray[np.float64],
        shape: tuple[int, int],
    ) -> float:
        """Return the share of the residents in the largest cluster of one kind connected through Moore neighbours."""
        grid = SchellingSystem._get_grid(residents, kinds=kinds, shape=shape)
        occupied = int(np.sum(grid != EMPTY_CELL))
        if not occupied:
            return 0.0
        largest = 0
        for kind in np.unique(grid[grid != EMPTY_CELL]):
            labels, count = ndimage.label(grid == kind, structure=np.ones((3, 3), dtype=int))
            if count:
                largest = max(largest, int(np.bincount(labels.ravel())[1:].max()))
        return largest / occupied

    @staticmethod
    def _get_observables(kinds: npt.NDArray[np.float64], shape: tuple[int, int]) -> tuple[Observable, ...]:
        """Return the observables `like_share` and `largest_cluster` of the residents."""
        return (
            Observable(
                'like_share',
                group='residents',
                kind=partial(SchellingSystem._get_like_share, kinds=kinds, shape=shape),
            ),
            Observable(
                'largest_cluster',
                group='residents',
                kind=partial(SchellingSystem._get_largest_cluster, kinds=kinds, shape=shape),
            ),
        )

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        if self.rule == 'blocks':
            return self._get_blocks()
        rng = check_random_state(self.random_state)
        width, height = (int(length) for length in self.shape)
        size = int(width * height * self.density)
        kinds = (rng.random(size) < self.minority).astype(float)
        residents = Element('residents', n_members=size)
        settings = self._get_rule_params()
        relocation = (
            RelocationInteraction('relocation', target='residents', threshold=self.threshold, kind=kinds)
            if self.rule == 'threshold'
            else RelocationInteraction(
                'relocation',
                target='residents',
                probability=settings['moving'],
                choices=int(settings['choices']),
                kind=kinds,
            )
        )
        system = System(
            self.label,
            elements=[residents],
            interactions=[relocation],
            space=LatticeSpace((width, height), boundary='fixed', capacity=1),
        )
        return system.set_params(observables=self._get_observables(kinds, (width, height)))

    def _get_blocks(self) -> System:
        """Return the system of the dwellers that move between blocks."""
        rng = check_random_state(self.random_state)
        settings = self._get_rule_params()
        width, height = (int(length) for length in self.shape)
        side = int(settings['side'])
        size = int(width * height * self.density)
        cells = rng.permutation(width * height)[:size]
        locations = [(int(cell % width), int(cell // width)) for cell in cells]
        blocks = [BlockMovesInteraction._get_block(location, side, width // side) for location in locations]
        space = LatticeSpace((width, height), boundary='fixed', capacity=1)
        x, y = np.array(locations).T
        dwellers = DwellerElement(
            'dwellers',
            block=np.array(blocks, dtype=float),
            values={'x': x, 'y': y},
            n_members=size,
            space=space,
        )
        moves = BlockMovesInteraction(
            'moves',
            target='dwellers',
            width=width,
            height=height,
            side=side,
            beta=settings['beta'],
            altruism=settings['altruism'],
            slope=settings['slope'],
            intercept=settings['intercept'],
            phase=PHASE,
        )
        block = Interaction(
            'block',
            roles={'target': 'dwellers'},
            laws=lambda s: [UpdateLaw(s.target, moves._set_block, phase=PHASE)],
        )
        return System(
            self.label,
            elements=[dwellers],
            interactions=[moves, block],
            space=space,
            solver=MesaSolver(phases={PHASE: {'activation': 'visits', 'groups': ('dwellers',)}}),
        )


SYSTEM = 'schelling'
SIDE, STEPS = 50, 50
BLOCKS, CELLS, BLOCK_STEPS = 16, 25, 75

observer = RerunObserver(
    SYSTEM,
    save_path=f'{SYSTEM}.rrd',
    blueprint='default',
    interval=1,
    visuals={'residents': ('agents', {'color_by': 'relocation.kind', 'color_range': (0.0, 1.0)})},
)
system = SchellingSystem(shape=(SIDE, SIDE), minority=0.5, threshold=0.4, random_state=0)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# Mild preferences, strong segregation
# ------------------------------------
# Every run records two segregation indices. The like-neighbour share `like_share`, the average share of a resident's
# neighbours that are of its kind, starts near one half for random placement. It should climb within a few dozen steps
# far above the threshold that residents ask for, and across thresholds the final share should exceed the threshold
# for every mild preference, Schelling's tipping. Very demanding residents never settle, and their segregation falls
# back as they keep moving. The share of the residents in the largest patch of one kind, `largest_cluster`, should
# grow as the patches merge.

like_share = np.asarray(trajectory.get_values('like_share'), dtype=float)
largest_cluster = np.asarray(trajectory.get_values('largest_cluster'), dtype=float)
thresholds = np.linspace(0.1, 0.8, 8)
finals = []
for threshold in thresholds:
    run = SchellingSystem(shape=(SIDE, SIDE), minority=0.5, threshold=threshold, random_state=0).prepare()
    finals.append(float(run.simulate(horizon=STEPS).get_values('like_share')[-1]))
fig, (series, sweep) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, like_share, label='like-neighbour share')
series.plot(trajectory.times, largest_cluster, label='share in the largest patch')
series.axhline(0.4, color='grey', linestyle=':', label='threshold 0.4')
series.set_xlabel('step')
series.set_ylabel('share')
series.set_title('Segregation emerges')
series.legend()
sweep.plot(thresholds, finals, 'o-', label='after 50 steps')
sweep.plot([0.1, 0.8], [0.1, 0.8], 'k:', label='threshold')
sweep.set_xlabel('threshold of similar neighbours')
sweep.set_ylabel('like-neighbour share')
sweep.set_title('Segregation exceeds the preference')
sweep.legend()
fig.tight_layout()
plt.show()

# %%
# The Big Sort
# ------------
# Bishop's hypothesis, Downey's Exercise 9-1: residents move for any reason, a tenth of them every step, and choose
# among `k` random empty cells the one with the most neighbours of their own kind. With one choice the moves are
# random and the like-neighbour share should stay at its initial value, and it should grow with the number of choices.

choices = [1, 2, 4, 8, 16]
sorted_shares = []
for count in choices:
    system = SchellingSystem(
        shape=(SIDE, SIDE),
        minority=0.5,
        rule='big-sort',
        rule_params={'choices': count},
        random_state=0,
    ).prepare()
    sorted_shares.append(float(system.simulate(horizon=STEPS).get_values('like_share')[-1]))
fig, axis = plt.subplots(figsize=(5, 4))
axis.plot(choices, sorted_shares, 'o-')
axis.set_xscale('log', base=2)
axis.set_xlabel('empty cells compared, k')
axis.set_ylabel('like-neighbour share')
axis.set_title('The Big Sort')
fig.tight_layout()
plt.show()

# %%
# Moves between blocks
# --------------------
# Under the rule `'blocks'` of Grauwin, Bertin, Lemoy, and Jensen, agents move between the blocks of a city, and a move
# is accepted with a logit probability of the change of utility, which mixes the mover's own utility of the density of
# its block with the change of the collective utility. Two hundred agents live on a 20 by 20 grid of sixteen 5 by 5
# blocks, half of the cells occupied, with the decreasing utility `u(rho) = 1 - 4 rho / 3` and the altruism 0.5. The
# spread of the block densities measures segregation: random placement gives the binomial standard deviation
# `sqrt(rho (1 - rho) / 25) = 0.1`, and full and empty blocks give 0.5. The spread should stay near the random value for
# small `beta`, rise steeply around `beta = 2`, and saturate near 0.5, and the histogram of block densities should turn
# from one bump around 0.5 into two peaks at 0 and 1.


def densities(trajectory, frame):
    """Return the density of every block at a frame."""
    blocks = trajectory.get_agents('dwellers', frame).values['block'].astype(int)
    return np.bincount(blocks, minlength=BLOCKS) / CELLS


@functools.cache
def final_densities(beta, seed):
    """Return the block densities after a run, once per inverse temperature and seed."""
    trajectory = (
        SchellingSystem(density=0.5, rule='blocks', rule_params={'beta': beta}, random_state=seed)
        .prepare()
        .simulate(horizon=BLOCK_STEPS)
    )
    return densities(trajectory, BLOCK_STEPS)


betas = np.linspace(0.5, 6.0, 12)
spreads = [np.mean([final_densities(beta, seed).std() for seed in range(2)]) for beta in betas]
fig, (sweep, histogram) = plt.subplots(1, 2, figsize=(10, 4))
sweep.plot(betas, spreads, 'o-')
sweep.axhline(0.1, color='grey', linestyle=':', label='random placement')
sweep.axhline(0.5, color='grey', linestyle='--', label='full and empty blocks')
sweep.axvline(2.0, color='C3', linestyle='--', label='beta = 2')
sweep.set_xlabel('inverse temperature beta')
sweep.set_ylabel('spread of block densities')
sweep.set_title('Segregation sets in above beta = 2')
sweep.legend()
bins = np.linspace(0, 1, 11)
for beta, color in ((1.0, 'C0'), (4.0, 'C1')):
    pooled = np.concatenate([final_densities(beta, seed) for seed in range(4)])
    histogram.hist(pooled, bins=bins, alpha=0.5, color=color, label=f'beta = {beta}')
histogram.set_xlabel('block density')
histogram.set_ylabel('blocks in four runs')
histogram.set_title('Even spread or full and empty blocks')
histogram.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must. On a 40 by 40 grid with a minority of 0.3, the like share
# starts at the random value, grows past 0.75, and equals the like share of the grid that `neighbors` computes; the
# Big Sort segregates more with more choices, the blocks split above the critical `beta`, and unknown rules and
# settings raise.


def _recorded(trajectory: TrajectoryResult, name: str) -> npt.NDArray[np.float64]:
    """Return the values of an observable of the run at every frame."""
    return np.asarray(trajectory.get_values(name), dtype=float)


def _kind_grid(system: BaseSystem, snapshot: object, shape: tuple[int, int]) -> npt.NDArray[np.float64]:
    """Return the grid of the kinds of the residents of a snapshot, `EMPTY_CELL` for empty cells."""
    kinds = np.asarray(system.system_.get_params()['relocation__kind'])[snapshot.members]
    grid = np.full(shape, EMPTY_CELL)
    places = np.asarray(snapshot.locations).astype(int)
    grid[places[:, 0], places[:, 1]] = kinds
    return grid


def _block_densities(trajectory: TrajectoryResult) -> npt.NDArray[np.float64]:
    """Return the densities of the 16 blocks of 25 cells of the block rule at the last frame."""
    blocks = np.asarray(trajectory.get_agents('dwellers', len(trajectory.times) - 1).values['block']).astype(int)
    return np.bincount(blocks, minlength=16) / 25


check_system(SchellingSystem(shape=(SIDE, SIDE), minority=0.5, threshold=0.4, random_state=0))

relaxed = SchellingSystem(shape=(40, 40), minority=0.3, threshold=0.5, random_state=0).prepare()
relaxed_run = relaxed.simulate(horizon=100)
like, cluster = _recorded(relaxed_run, 'like_share'), _recorded(relaxed_run, 'largest_cluster')
assert abs(like[0] - (0.3**2 + 0.7**2)) <= 0.03
assert like[-1] > 0.75
assert cluster[-1] > cluster[0]
assert np.all((cluster > 0) & (cluster <= 1))
for frame in (0, 50, 100):
    grid = _kind_grid(relaxed, relaxed_run.get_agents('residents', frame), (40, 40))
    share = neighbors(grid, kind='like-share', kind_params={'empty': EMPTY_CELL, 'periodic': False}).share[0]
    assert abs(share - like[frame]) <= 1e-12

assert [item.label for item in SchellingSystem(shape=(8, 8), random_state=0).prepare().observables_] == [
    'like_share',
    'largest_cluster',
]
assert SchellingSystem(shape=(10, 10), rule='blocks', random_state=0).prepare().observables_ == ()

big_sort = {}
for count in (1, 4, 10):
    sorting = SchellingSystem(rule='big-sort', rule_params={'choices': count}, random_state=0)
    big_sort[count] = _recorded(sorting.prepare().simulate(horizon=100), 'like_share')[-1]
start = _recorded(SchellingSystem(shape=(20, 20), random_state=0).prepare().simulate(horizon=0), 'like_share')[0]
assert abs(big_sort[1] - start) < 0.05
assert start < big_sort[4] < big_sort[10]

hot = _block_densities(
    SchellingSystem(density=0.5, rule='blocks', rule_params={'beta': 1.0}, random_state=0).prepare().simulate(100),
)
cold = _block_densities(
    SchellingSystem(density=0.5, rule='blocks', rule_params={'beta': 3.0}, random_state=0).prepare().simulate(100),
)
assert cold.std() > 2 * hot.std()
assert np.abs(hot - 0.5).max() < 0.4
assert cold.min() < 0.2
assert cold.max() > 0.8

for settings, message in [
    ({'rule': 'random'}, r"Unknown rule 'random' of SchellingSystem.*threshold, big-sort, blocks"),
    ({'rule_params': {'choices': 3}}, r"unknown key 'choices' of the rule 'threshold'"),
    ({'minority': 1.5}, r'minority of SchellingSystem must lie in \[0, 1\]'),
    ({'shape': (12, 12), 'rule': 'blocks'}, r'side 5 of the blocks of SchellingSystem must divide the shape'),
]:
    with expect_error(ValidationError, message):
        SchellingSystem(**settings).prepare()
