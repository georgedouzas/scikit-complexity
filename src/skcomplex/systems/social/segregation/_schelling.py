"""Segregation systems: residential sorting of agents on a grid, cell by cell or block by block."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, cast, runtime_checkable

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ...general.agents import MovementInteraction

PHASE = 'default'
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


@runtime_checkable
class ResidentView(AgentViewProtocol, Protocol):
    """View of a resident of the Schelling system, with its kind as an attribute."""

    kind: float


class ResidentElement(Element):
    """Resident of the Schelling system.

    It moves to an empty cell while too few neighbours share its kind.

    Args:
        label:
            The label of the agent or group.

        kind:
            The kind of the resident, 0 or 1.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.segregation import ResidentElement
        >>> group = ResidentElement('residents', kind=1.0, n_members=10)
        >>> group.label, group.n_members
        ('residents', 10)
    """

    _visual = ('agents', {'color_by': 'kind', 'color_range': (0.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        kind: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.kind = kind


class RelocationInteraction(MovementInteraction):
    """Relocation of the Schelling system.

    Every step every resident, in random order, moves to a random empty cell when the share of its neighbours of its own
    kind is below the threshold. With `choices`, the Big Sort of Bishop's hypothesis, every resident moves with the
    probability `probability` whatever its neighbours, to the cell with the highest share of neighbours of its own kind
    among `choices` random empty cells, the first of them on ties.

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

    Examples:
        >>> from skcomplex.systems.social.segregation import RelocationInteraction
        >>> RelocationInteraction('relocation', target='residents').target
        'residents'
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
    ) -> None:
        super().__init__(label, target=target, probability=probability, phase=phase)
        self.choices = choices
        self.threshold = threshold

    def _get_destination(self, agent: AgentViewProtocol, system: SystemViewProtocol, occupied: set[object]) -> object:
        """Return a random empty cell for a resident with too few similar neighbours.

        It is `None` to stay.
        """
        if not isinstance(agent, ResidentView) or not isinstance(system, SystemView):
            return None
        if self.choices is not None:
            return self._get_sorted_destination(agent, system)
        neighbors = [item for item in agent.get_neighbors() if isinstance(item, ResidentView)]
        if not neighbors:
            return None
        similar = sum(neighbor.kind == agent.kind for neighbor in neighbors) / len(neighbors)
        return system.get_random_empty_cell() if similar < system.get_parameter('threshold') else None

    def _get_sorted_destination(self, resident: ResidentView, system: SystemView) -> object:
        """Return the empty cell with the highest share of similar neighbours.

        It is chosen among random empty cells.
        """
        storage = system.storage
        if storage.get('time') != system.time:
            storage['time'] = system.time
            storage['kinds'] = {
                item.location_key: item.kind for item in cast(list[ResidentView], system.get_agents(self.target))
            }
        kinds = storage['kinds']
        if not isinstance(kinds, dict):
            return None
        width, height = system.dimensions or (0, 0)
        best, best_share = None, -1.0
        for _ in range(int(self.choices or 0)):
            cell = system.get_random_empty_cell()
            column, row = (int(item) for item in np.asarray(cell).ravel())
            around = [
                kinds[column + dx, row + dy]
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if (dx or dy)
                and 0 <= column + dx < width
                and 0 <= row + dy < height
                and (column + dx, row + dy) in kinds
            ]
            share = sum(kind == resident.kind for kind in around) / len(around) if around else 0.0
            if share > best_share:
                best, best_share = cell, share
        if best is not None:
            kinds.pop(resident.location_key, None)
            kinds[tuple(int(item) for item in np.asarray(best).ravel())] = resident.kind
        return best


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

    Examples:
        >>> from skcomplex.systems.social.segregation import DwellerElement
        >>> group = DwellerElement('dwellers', n_members=10)
        >>> group.label, group.n_members
        ('dwellers', 10)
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

    Examples:
        >>> from skcomplex.systems.social.segregation import BlockMovesInteraction
        >>> BlockMovesInteraction('moves', target='dwellers', side=4).schedule
        'member'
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
        before = np.array([counts.get(origin, 0), counts.get(destination, 0)]) / cells
        after = before + np.array([-1, 1]) / cells
        slope, intercept = self.slope, self.intercept
        own = slope * (after[1] - before[0])
        total = cells * float(
            (after * (slope * after + intercept)).sum() - (before * (slope * before + intercept)).sum(),
        )
        change = (1 - self.altruism) * own + self.altruism * total
        return float(1 / (1 + np.exp(np.clip(self.beta * change, -50, 50))))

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
        column, row = (int(item) for item in np.ravel(np.asarray(location)))
        return (row // side) * columns + column // side


class SchellingSystem(BaseSystem):
    """A Schelling segregation system on a grid with at most one resident per cell.

    The rule `'threshold'` is Schelling's: every step every resident whose share of neighbours of its own kind is below
    the threshold moves to a random empty cell. The rule `'big-sort'`, Downey's Exercise 9-1 after Bishop's hypothesis,
    makes residents move for any reason, a share `moving` of them every step, and choose among `choices` random empty
    cells the one with the highest share of neighbours of its own kind, so the threshold plays no part. Both have the
    group `residents` of two kinds. The rule `'blocks'`, the stochastic model of Grauwin et al., splits the grid into
    square blocks of side `side` and makes dwellers of one kind move to a random empty cell of another block with the
    probability `1 / (1 + exp(beta * dU))`, where `dU` weighs the change of their utility `slope * rho + intercept` in
    the block density `rho` against the change of the global utility by `altruism`. It segregates above `beta = 2` and
    has the group `dwellers`, whose state `block` holds the block of every dweller.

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

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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

    Examples:
        >>> from skcomplex.systems.social.segregation import SchellingSystem
        >>> SchellingSystem(shape=(10, 10), density=0.5, random_state=0).prepare().system_.elements[0].n_members
        50
        >>> blocks = SchellingSystem(shape=(8, 8), density=0.5, rule='blocks', rule_params={'side': 4}, random_state=0)
        >>> blocks.prepare().system_.elements[0].label
        'dwellers'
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
        until: float | None = 50,
        dt: float | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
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

    def _prepare(self, context: None = None) -> None:
        """Set `system_` to the components built from the model parameters."""
        super()._prepare(context)
        if self.rule == 'blocks':
            self.system_ = self._get_blocks()
            return
        rng = check_random_state(self.random_state)
        width, height = (int(length) for length in self.shape)
        size = int(width * height * self.density)
        kinds = (rng.random(size) < self.minority).astype(float)
        residents = ResidentElement('residents', kind=kinds, n_members=size)
        settings = self._get_rule_params()
        relocation = (
            RelocationInteraction('relocation', target='residents', threshold=self.threshold)
            if self.rule == 'threshold'
            else RelocationInteraction(
                'relocation',
                target='residents',
                probability=settings['moving'],
                choices=int(settings['choices']),
            )
        )
        self.system_ = System(
            self.label,
            elements=[residents],
            interactions=[relocation],
            space=LatticeSpace((width, height), boundary='fixed', capacity=1),
        )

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
