"""
# Meadow capacity

Cows graze a meadow for a summer of 25 weeks. Each cow eats the grass of its patch and moves to the nearest free patch
with enough grass, and a cow that finds none dies. A small herd lives through the summer, while a herd too large for
the meadow grazes it bare and dies out within weeks, which brackets how many cows the meadow can carry.
"""

# %%
# The example builds `MeadowCapacitySystem` with 80 cows on a meadow of 40 by 40 patches. The observer saves every week
# with the default blueprint, whose primary view shows the grass and the cows.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.agents import MovementInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import pairs
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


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
    """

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


SYSTEM = 'meadow_capacity'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = MeadowCapacitySystem(cows=80, random_state=0).prepare().simulate(horizon=25, observers=[observer])

# %%
# Herds of different sizes
# ------------------------
# Without regrowth the meadow feeds `width * height / 25 = 64` cows for the summer. With regrowth herds of up to 80
# cows should all survive the summer, above that bound, while larger herds should collapse once the grass is gone.

fig, ax = plt.subplots(figsize=(8, 4))
for herd in [40, 80, 160, 320]:
    trajectory = MeadowCapacitySystem(cows=herd, random_state=0).prepare().simulate(horizon=25)
    ax.plot(trajectory.times, trajectory.get_values('cows.count'), 'o-', markersize=3, label=f'{herd} cows')
ax.axhline(64, color='black', linestyle='--', label='capacity without regrowth')
ax.set_xlabel('week')
ax.set_ylabel('cows alive')
ax.set_title('Up to 80 cows live through the summer, larger herds collapse')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the meadow runs nested in a farm, and regrowth raises its
# carrying capacity.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


check_system(MeadowCapacitySystem(cows=80, random_state=0))

# Check that the meadow placed as the subsystem `farm` runs as the meadow at the root.
for growth in [0.0, 0.2]:
    root = _run_until(MeadowCapacitySystem(growth=growth, random_state=0), 25, random_state=0)
    nested = MeadowCapacitySystem(growth=growth, random_state=0).prepare().system_.set_params(label='farm')
    farm = _run_until(System(systems=[nested]), 25, random_state=0)
    assert farm.get_values('farm/cows.count').tolist() == root.get_values('cows.count').tolist()
    assert {interaction.pasture for interaction in nested.interactions} == {'pasture'}

# Check that a meadow without regrowth starves its cows within the summer, and regrowth feeds them.
barren = _run_until(MeadowCapacitySystem(cows=80, growth=0.0, random_state=0), 25, random_state=0)
growing = _run_until(MeadowCapacitySystem(cows=80, growth=0.2, random_state=0), 25, random_state=0)
assert barren.get_values('cows.count')[-1] == 0
assert growing.get_values('cows.count')[-1] == 80


# Check that a meadow of 1600 patches carries 61 cows without regrowth and 80 with it, and loses larger herds.
def survivors(cows, growth):
    trajectory = _run_until(
        MeadowCapacitySystem(cows=cows, growth=growth, random_state=0),
        25,
        random_state=0,
    )
    return len(trajectory.get_agents('cows', len(trajectory.times) - 1).ids)


assert survivors(61, 0.0) == 61
assert survivors(80, 0.0) == 0
assert survivors(80, 0.2) == 80
assert survivors(160, 0.2) == 0
assert '\nReferences:\n' in str(MeadowCapacitySystem.__doc__)
