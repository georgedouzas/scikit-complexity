"""
# Shepherding

A shepherd brings a scattered flock to a goal by alternating two moves: it collects the sheep furthest from the flock,
and when the flock is compact, drives it from behind towards the goal. Sheep flee the shepherd while they keep together
and apart, so the flock moves as one.
"""

# %%
# The example builds `ShepherdingSystem` with thirty sheep, and the observer saves every step with the default
# blueprint, whose primary view is the field with the sheep and the shepherd.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state

N_WEIGHTS = 5


class HerdedSheepView(AgentViewProtocol, Protocol):
    """View of a herded sheep, with its states as attributes.

    The rules of `HerdedSheepElement` read them with checked types.
    """

    hx: float
    hy: float


class HerdedSheepElement(Element):
    """Sheep of a herded flock, an agent with a heading.

    A shepherding interaction moves it.

    Args:
        label:
            The label of the sheep or of the flock.

        hx:
            The first component of the heading of the last move.

        hy:
            The second component of the heading of the last move.

        values:
            Further values by name, such as the coordinates `x` and `y` of the sheep, or `None`.

        n_members:
            The number of sheep, or `None` for one.

        space:
            The pasture the sheep move on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {})

    def __init__(
        self,
        label: str,
        *,
        hx: float | Array = 0.0,
        hy: float | Array = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.hx = hx
        self.hy = hy


class ShepherdView(AgentViewProtocol, Protocol):
    """View of a shepherd, with its states as attributes.

    The rules of `ShepherdElement` read them with checked types.
    """

    driving: float


class ShepherdElement(Element):
    """Shepherd of a flock, an agent with a mode.

    The mode records whether it collects stray sheep or drives the flock.

    Args:
        label:
            The label of the shepherd or of the group of shepherds.

        driving:
            1 while the shepherd drives the flock and 0 while it collects a stray sheep.

        values:
            Further values by name, such as the coordinates `x` and `y` of the shepherd, or `None`.

        n_members:
            The number of shepherds, or `None` for one.

        space:
            The pasture the shepherds move on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {})

    def __init__(
        self,
        label: str,
        *,
        driving: Annotated[float | Array, FiniteEnumeratedSet([0, 1])] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.driving = driving


class ShepherdingInteraction(Interaction):
    """Herding of a flock towards a goal by a shepherd.

    The shepherd collects stray sheep and drives the flock from behind.

    Following Strömbom et al. (2014), a sheep within `rs` of the shepherd moves the distance `delta` along `h H + c C +
    rho_a R_a + rho_s R_s + e E`, of unit vectors: its last heading `H`, the attraction `C` to the centre of its `n`
    nearest neighbours, the repulsion `R_a` from the sheep closer than `ra`, the repulsion `R_s` from the shepherd, and
    noise `E`. A sheep far from the shepherd grazes, a random step with the probability `graze`, and is repelled by
    close sheep. The shepherd collects the sheep furthest from the centre of the flock once it is further than `ra
    N^(2/3)`, heading to the point `ra` behind it, and otherwise drives the flock from the point `ra sqrt(N)` behind
    its centre, opposite the goal. It moves at the speed `delta_s` with noise, and stands still within `3 ra` of a
    sheep.

    Args:
        label:
            The label of the interaction.

        sheep:
            The path of the flock.

        shepherds:
            The path of the group of the shepherd.

        goal:
            The position of the goal.

        ra:
            The distance of repulsion between sheep.

        rs:
            The distance at which sheep detect the shepherd.

        n:
            The number of nearest neighbours whose centre attracts a sheep.

        weights:
            The weights `(h, c, rho_a, rho_s, e)` of the heading, the attraction, the two repulsions, and the noise.

        delta:
            The step of a sheep.

        delta_s:
            The step of the shepherd.

        graze:
            The probability of a grazing step.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        sheep: Role,
        shepherds: Role,
        goal: Sequence[float] = (0.0, 0.0),
        ra: float = 2.0,
        rs: float = 65.0,
        n: int = 20,
        weights: Sequence[float] = (0.5, 1.05, 2.0, 1.0, 0.3),
        delta: float = 1.0,
        delta_s: float = 1.5,
        graze: float = 0.05,
    ) -> None:
        super().__init__(label)
        self.sheep = sheep
        self.shepherds = shepherds
        self.goal = goal
        self.ra = ra
        self.rs = rs
        self.n = n
        self.weights = weights
        self.delta = delta
        self.delta_s = delta_s
        self.graze = graze

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the herding rule.

        Args:
            context:
                The namespace of the symbols the laws can use.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._herd)]

    def _herd(self, system: SystemView) -> None:
        """Move every sheep and every shepherd from the positions at the start of the step.

        Args:
            system:
                The system.
        """
        flock = cast(list[HerdedSheepView], system.get_agents(self.sheep))
        dogs = cast(list[ShepherdView], system.get_agents(self.shepherds))
        sheep = np.array([np.asarray(item.location, dtype=float) for item in flock])
        shepherds = np.array([np.asarray(item.location, dtype=float) for item in dogs])
        headings = np.array([[item.hx, item.hy] for item in flock])
        ra = system.get_parameter('ra')
        moved, headings = self._move_sheep(sheep, shepherds, headings, system)
        targets, driving = self._get_targets(sheep, shepherds, ra)
        steps = self._get_unit(targets - shepherds) + 0.3 * self._get_unit(
            system.random_state.normal(size=shepherds.shape),
        )
        distances = np.linalg.norm(sheep[None, :, :] - shepherds[:, None, :], axis=2)
        blocked = distances.min(axis=1) < 3 * ra
        shepherds = shepherds + np.where(blocked[:, None], 0.0, system.get_parameter('delta_s') * self._get_unit(steps))
        width, height = system.dimensions or (np.inf, np.inf)
        for sheep_view, position, heading in zip(flock, moved, headings, strict=True):
            sheep_view.move_to(self._get_inside(position, width, height))
            sheep_view.hx, sheep_view.hy = float(heading[0]), float(heading[1])
        for dog, position, mode in zip(dogs, shepherds, driving, strict=True):
            dog.move_to(self._get_inside(position, width, height))
            dog.driving = float(mode)

    def _move_sheep(
        self,
        sheep: Array,
        shepherds: Array,
        headings: Array,
        system: SystemView,
    ) -> tuple[Array, Array]:
        """Return the new positions and headings of the sheep, with the parameters of the interaction."""
        h, c, rho_a, rho_s, e = (system.get_parameter(f'weights[{index}]') for index in range(N_WEIGHTS))
        rng = system.random_state
        offsets = sheep[:, None, :] - sheep[None, :, :]
        distances = np.linalg.norm(offsets, axis=2)
        np.fill_diagonal(distances, np.inf)
        close = distances < system.get_parameter('ra')
        repulsion = self._get_unit((offsets * close[:, :, None] / np.maximum(distances, 1e-9)[:, :, None]).sum(axis=1))
        nearest = np.argsort(distances, axis=1)[:, : self.n]
        attraction = self._get_unit(sheep[nearest].mean(axis=1) - sheep)
        dog_offsets = sheep[:, None, :] - shepherds[None, :, :]
        dog_distances = np.linalg.norm(dog_offsets, axis=2)
        alert = dog_distances.min(axis=1) < system.get_parameter('rs')
        fear = self._get_unit((dog_offsets / np.maximum(dog_distances, 1e-9)[:, :, None]).sum(axis=1))
        noise = self._get_unit(rng.normal(size=sheep.shape))
        herded = h * self._get_unit(headings) + c * attraction + rho_a * repulsion + rho_s * fear + e * noise
        grazing = rho_a * repulsion + (rng.random(len(sheep)) < system.get_parameter('graze'))[:, None] * noise
        heading = np.where(alert[:, None], self._get_unit(herded), grazing)
        return sheep + system.get_parameter('delta') * heading, heading

    def _get_targets(self, sheep: Array, shepherds: Array, ra: float) -> tuple[Array, Array]:
        """Return the points the shepherds head to and whether each drives the flock, with the radius `ra`."""
        centre, goal = sheep.mean(axis=0), np.asarray(self.goal, dtype=float)
        spread = np.linalg.norm(sheep - centre, axis=1)
        stray = int(np.argmax(spread))
        if spread[stray] > ra * len(sheep) ** (2 / 3):
            target = sheep[stray] + ra * self._get_unit((sheep[stray] - centre)[None, :])[0]
            return np.broadcast_to(target, shepherds.shape), np.zeros(len(shepherds), dtype=bool)
        target = centre + ra * np.sqrt(len(sheep)) * self._get_unit((centre - goal)[None, :])[0]
        return np.broadcast_to(target, shepherds.shape), np.ones(len(shepherds), dtype=bool)

    def _get_unit(self, vectors: Array) -> Array:
        """Return the vectors scaled to unit length.

        Zero vectors stay unchanged.
        """
        lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.where(lengths > 0, lengths, 1.0)

    def _get_inside(self, position: Array, width: float, height: float) -> tuple[float, float]:
        """Return a position clipped to the field."""
        margin = 1e-6
        return float(np.clip(position[0], margin, width - margin)), float(np.clip(position[1], margin, height - margin))


class ShepherdingSystem(BaseSystem):
    """A shepherd that collects a scattered flock and drives it to a goal.

    It is the heuristic of Strömbom et al.

    The sheep start scattered in the middle of a square field and the shepherd behind them, opposite the goal. Sheep
    flee a near shepherd while they keep together and apart, and graze otherwise. The shepherd alternates between
    collecting the sheep furthest from the flock and driving the flock from behind towards the goal, and the zig-zag of
    this alternation brings the flock to the goal in a few hundred steps. The system has the agent groups `sheep` and
    `shepherds`, the latter of one shepherd.

    Args:
        n_sheep:
            The number of sheep.

        size:
            The side of the square field.

        goal:
            The position of the goal.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial positions.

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
        - Strömbom et al. 2014
        - Long et al. 2020
    """

    _topics = ('shepherding', 'herding', 'agents', 'swarm control')

    def __init__(
        self,
        *,
        n_sheep: int = 30,
        size: float = 100.0,
        goal: tuple[float, float] = (5.0, 5.0),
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
        self.n_sheep = n_sheep
        self.size = size
        self.goal = goal

    def _build_system(self) -> System:
        """Return the system of a shepherd that drives a scattered flock to a goal."""
        rng = check_random_state(self.random_state)
        positions = rng.uniform(0.4 * self.size, 0.7 * self.size, (self.n_sheep, 2))
        space = ContinuousSpace(extent=(self.size, self.size))
        sheep = HerdedSheepElement(
            'sheep',
            values={'x': positions[:, 0], 'y': positions[:, 1]},
            n_members=self.n_sheep,
            space=space,
        )
        dogs = ShepherdElement(
            'shepherds',
            values={'x': [0.9 * self.size], 'y': [0.9 * self.size]},
            n_members=1,
            space=space,
        )
        herding = ShepherdingInteraction(
            'herding',
            sheep='sheep',
            shepherds='shepherds',
            goal=self.goal,
            n=max(1, round(0.9 * self.n_sheep)),
        )
        return System(
            self.label,
            elements=[sheep, dogs],
            interactions=[herding],
            space=space,
        )


SYSTEM = 'shepherding'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = ShepherdingSystem(random_state=0).prepare().simulate(observers=[observer], horizon=200)

# %%
# Path of the flock to the goal
# -----------------------------
# The centre of the flock should approach the goal at `(5, 5)`, while the shepherd zig-zags behind it.

centres = np.array([np.asarray(trajectory.get_agents('sheep', f).locations, float).mean(axis=0) for f in range(201)])
dog = np.array([np.asarray(trajectory.get_agents('shepherds', f).locations, float)[0] for f in range(201)])
fig, (field, distance) = plt.subplots(1, 2, figsize=(11, 4.5))
field.plot(*centres.T, label='centre of the flock')
field.plot(*dog.T, lw=0.6, label='shepherd')
field.plot(5, 5, '*', markersize=14, color='black', label='goal')
field.set_xlim(0, 100)
field.set_ylim(0, 100)
field.set_aspect('equal')
field.set_title('Paths in the field')
field.legend(fontsize=8)
distance.plot(np.linalg.norm(centres - 5.0, axis=1))
distance.set_xlabel('step')
distance.set_ylabel('distance of the flock to the goal')
distance.set_title('The flock reaches the goal')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the shepherd brings the centre of the flock to the goal within
# 200 steps, and sheep with no weights and no grazing stand still.

check_system(ShepherdingSystem(random_state=0))

for seed in range(3):
    run = ShepherdingSystem(random_state=seed).prepare().simulate(horizon=200)
    distances = [
        np.linalg.norm(np.asarray(run.get_agents('sheep', frame).locations, dtype=float).mean(axis=0) - 5.0)
        for frame in range(201)
    ]
    assert distances[0] > 60
    assert min(distances) < 5
    driving = [float(run.get_agents('shepherds', frame).values['driving'][0]) for frame in range(1, 201)]
    assert np.mean(driving) > 0.5

built = ShepherdingSystem(random_state=0).prepare().system_
moving = built.prepare().simulate(horizon=5)
assert not np.allclose(moving.get_agents('sheep', 5).locations, moving.get_agents('sheep', 0).locations)
still = built.set_params(herding__weights=(0.0,) * 5, herding__graze=0.0).prepare().simulate(horizon=5)
np.testing.assert_allclose(still.get_agents('sheep', 5).locations, still.get_agents('sheep', 0).locations)
