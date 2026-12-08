"""Billiard systems.

Free particles reflect off the walls of Sinai and mushroom tables and off three open discs.

`ANGLES` holds the polar angles of the centers of the three discs, one below the origin and two above it. `WALLS` holds
the walls of every table.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import EventLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.particles import FreeFlightInteraction

ANGLES = (-math.pi / 2, math.pi / 6, 5 * math.pi / 6)
TABLES = ('sinai', 'mushroom', 'three_disk')
WALLS = {
    'sinai': (
        ('right_wall', 1),
        ('left_wall', -1),
        ('top_wall', 1),
        ('bottom_wall', -1),
        ('disc', -1),
    ),
    'mushroom': (
        ('cap', 1),
        ('cap_floor', -1),
        ('right_stem_wall', 1),
        ('left_stem_wall', -1),
        ('stem_floor', -1),
    ),
    'three_disk': (('disc_0', -1), ('disc_1', -1), ('disc_2', -1)),
}


class MushroomBilliardElement(Element):
    """Free particle in a mushroom table.

    The table is a half disc cap on a stem, whose sizes are parameters of `BilliardTableInteraction`.

    The particle flies straight, and reflects specularly off the cap, the floor of the cap beside the stem, the walls of
    the stem, and its floor. Its phase space mixes regular orbits that stay in the cap with chaotic orbits that enter
    the stem.

    Args:
        label:
            The label of the particle.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        vx:
            The initial first velocity.

        vy:
            The initial second velocity.

    Attributes:
        default_visual_:
            How the particle is drawn by default, the `_visual` of its class.

    Examples:
        >>> from skcomplex.systems.physics.nonlinear_oscillators import MushroomBilliardElement
        >>> MushroomBilliardElement('ball').vx
        0.6
    """

    def __init__(self, label: str, *, x: float = 0.1, y: float = 0.6, vx: float = 0.6, vy: float = 0.8) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy


class SinaiBilliardElement(Element):
    """Free particle in the Sinai billiard.

    The table is a square with a central disc, whose sizes `half_side` and `radius` are parameters of
    `BilliardTableInteraction`.

    The particle flies straight, and its specular reflections off the four walls and the disc make its motion ergodic
    and chaotic.

    Args:
        label:
            The label of the particle.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        vx:
            The initial first velocity.

        vy:
            The initial second velocity.

    Attributes:
        default_visual_:
            How the particle is drawn by default, the `_visual` of its class.

    Examples:
        >>> from skcomplex.systems.physics.nonlinear_oscillators import SinaiBilliardElement
        >>> SinaiBilliardElement('ball').vy
        0.8
    """

    @staticmethod
    def _get_sinai_walls(half_side: float, radius: float, **_: float) -> list[np.ndarray]:
        """Return the square wall and central disc of a Sinai table as closed polylines."""
        square = half_side * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
        angles = np.linspace(0.0, 2 * np.pi, 100)
        return [square, radius * np.column_stack([np.cos(angles), np.sin(angles)])]

    _visual = (
        'bodies',
        {'positions': ('x', 'y'), 'trail': None, 'outline': _get_sinai_walls},
    )

    def __init__(self, label: str, *, x: float = 0.1, y: float = 0.6, vx: float = 0.6, vy: float = 0.8) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy


class ThreeDiskBilliardElement(Element):
    """Free particle scattered by three discs at the corners of a triangle.

    The radius `radius` of the discs and the side `spacing` of the triangle are parameters of
    `BilliardTableInteraction`.

    The centers of the discs lie at the distance `spacing / √3` from the origin, at the polar angles `-π / 2`,
    `π / 6`, and `5 π / 6`. The particle flies straight and reflects specularly off the discs. The billiard is open,
    so almost every particle leaves the scattering region after a finite number of collisions, and the number of
    collisions depends on the incoming direction in a fractal way.

    Args:
        label:
            The label of the particle.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        vx:
            The initial first velocity.

        vy:
            The initial second velocity.

    Examples:
        >>> from skcomplex.systems.physics.nonlinear_oscillators import ThreeDiskBilliardElement
        >>> ThreeDiskBilliardElement('ball').x
        0.1
    """

    @staticmethod
    def _get_three_disk_walls(spacing: float, radius: float, **_: float) -> list[np.ndarray]:
        """Return the three discs of an open three-disk billiard as closed polylines."""
        angles = np.linspace(0.0, 2 * np.pi, 100)
        circle = radius * np.column_stack([np.cos(angles), np.sin(angles)])
        distance = spacing / math.sqrt(3)
        return [circle + distance * np.array([math.cos(angle), math.sin(angle)]) for angle in ANGLES]

    _visual = (
        'bodies',
        {'positions': ('x', 'y'), 'trail': None, 'outline': _get_three_disk_walls},
    )

    def __init__(self, label: str, *, x: float = 0.1, y: float = 0.6, vx: float = 0.6, vy: float = 0.8) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy


class BilliardTableInteraction(Interaction):
    """Specular reflection of a particle off the walls of a billiard table.

    When the guard `g` of a wall crosses zero in the direction `WALLS` gives, the velocity `v = (vx, vy)` of the
    particle becomes `v - 2 (v . n) n / |n|²`, with the normal `n` the gradient of `g` in the position `(x, y)`. Each
    wall is an event named after it, and some apply only where a condition holds:

    - `'right_wall'`, `'left_wall'`, `'top_wall'`, and `'bottom_wall'` are the sides `x = ±half_side` and `y =
      ±half_side` of the Sinai square, and `'disc'` its central disc of radius `radius`.
    - `'cap'` is the circle of radius `radius` above `y = 0`, `'cap_floor'` the line `y = 0` beside the stem,
      `'right_stem_wall'` and `'left_stem_wall'` the lines `x = ±width` below it, and `'stem_floor'` the line `y =
      -height` of the mushroom.
    - `'disc_0'`, `'disc_1'`, and `'disc_2'` are the discs of radius `radius` of the three-disk table, centered at the
      distance `spacing / √3` from the origin at the polar angles of `ANGLES`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.

        table:
            `'sinai'`, `'mushroom'`, or `'three_disk'`.

        half_side:
            The half side of the Sinai square.

        radius:
            The radius of the disc of the Sinai table, of the cap of the mushroom, or of the discs of the three-disk
            table.

        width:
            The half width of the stem of the mushroom.

        height:
            The height of the stem of the mushroom.

        spacing:
            The distance between the centers of the discs of the three-disk table.

    Raises:
        ValidationError:
            The table is unknown.

    Examples:
        >>> from skcomplex.systems.physics.nonlinear_oscillators import BilliardTableInteraction
        >>> BilliardTableInteraction('walls', target='particle', table='mushroom', radius=1.0).radius
        1.0
    """

    _law_classes = (EventLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        table: str = 'sinai',
        half_side: Annotated[float, RealSet.open(0, oo)] = 1.0,
        radius: Annotated[float, RealSet.open(0, oo)] = 0.4,
        width: Annotated[float, RealSet.open(0, oo)] = 0.4,
        height: Annotated[float, RealSet.open(0, oo)] = 1.0,
        spacing: Annotated[float, RealSet.open(0, oo)] = 2.4,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.table = table
        self.half_side = half_side
        self.radius = radius
        self.width = width
        self.height = height
        self.spacing = spacing

    def _get_guard(self, wall: str, p: SimpleNamespace) -> Expression:
        """Return the guard of a wall, an expression of the position that is zero on the wall."""
        if wall.startswith('disc_'):
            angle = ANGLES[int(wall.removeprefix('disc_'))]
            distance = p.spacing / math.sqrt(3)
            return (p.x - distance * math.cos(angle)) ** 2 + (p.y - distance * math.sin(angle)) ** 2 - p.radius**2
        guards = {
            'right_wall': lambda: p.x - p.half_side,
            'left_wall': lambda: p.x + p.half_side,
            'top_wall': lambda: p.y - p.half_side,
            'bottom_wall': lambda: p.y + p.half_side,
            'disc': lambda: p.x**2 + p.y**2 - p.radius**2,
            'cap': lambda: p.x**2 + p.y**2 - p.radius**2,
            'cap_floor': lambda: p.y,
            'right_stem_wall': lambda: p.x - p.width,
            'left_stem_wall': lambda: p.x + p.width,
            'stem_floor': lambda: p.y + p.height,
        }
        return SR(guards[wall]())

    def _get_region(self, wall: str, p: SimpleNamespace) -> object:
        """Return the condition under which a wall reflects, or `None` when all of it does."""
        regions = {
            'cap': lambda: p.y > 0,
            'cap_floor': lambda: abs(p.x) > p.width,
            'right_stem_wall': lambda: p.y < 0,
            'left_stem_wall': lambda: p.y < 0,
        }
        return regions[wall]() if wall in regions else None

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The table is unknown.
        """
        super()._check()
        if self.table not in TABLES:
            error_msg = f'The table of {self._get_owner()} is {self.table!r}. Use one of {", ".join(TABLES)}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the events that reflect the velocity about the normal of every wall of the table.

        Args:
            context:
                The namespace of the particle, the sizes of the table, and the time `t`.
        """
        super()._prepare(context)
        particle = context.target
        p = SimpleNamespace(
            x=particle.x,
            y=particle.y,
            half_side=context.half_side,
            radius=context.radius,
            width=context.width,
            height=context.height,
            spacing=context.spacing,
        )
        x, y = SR.symbol('_x'), SR.symbol('_y')
        velocities = [particle.vx, particle.vy]
        laws = []
        for wall, direction in WALLS[self.table]:
            guard = self._get_guard(wall, p)
            flat = guard.subs({p.x: x, p.y: y})
            normal = [SR(flat.diff(x)).subs({x: p.x, y: p.y}), SR(flat.diff(y)).subs({x: p.x, y: p.y})]
            speed = sum((v * n for v, n in zip(velocities, normal, strict=True)), SR(0))
            scale = 2 * speed / sum((n**2 for n in normal), SR(0))
            reset = {v: v - scale * n for v, n in zip(velocities, normal, strict=True)}
            region = self._get_region(wall, p)
            if region is not None:
                reset = {v: where(region, value, v) for v, value in reset.items()}
            laws.append(EventLaw(guard, reset, direction, label=wall))
        self.laws_ = laws


class BilliardsSystem(BaseSystem):
    """A particle moving freely on a billiard table.

    The particle reflects specularly off the walls of the table.

    The Sinai table is the square `[-half_side, half_side]²` with a disc of radius `disc_radius` at its center, and its
    motion is chaotic. The mushroom table is the upper half of a disc of radius `cap_radius` on a stem of half width
    `width` and height `height`, and its phase space mixes regular orbits that stay in the cap with chaotic orbits that
    enter the stem. The three-disk table is open: three discs of radius `disc_radius` sit at the corners of an
    equilateral triangle of side `spacing` centered at the origin, with one disc below the origin. A particle that comes
    from far away is scattered chaotically between the discs and leaves again, and the number of its collisions and its
    outgoing angle depend on its incoming direction through a fractal scattering function. Every bounce is an event, and
    the speed is conserved. The system has the position `particle.x`, `particle.y` and the velocity `particle.vx`,
    `particle.vy`.

    `simulate()` runs to time 20 in frames 0.05 apart by default.

    Args:
        table:
            `'sinai'`, `'mushroom'`, or `'three_disk'`.

        x:
            The initial horizontal position.

        y:
            The initial vertical position.

        vx:
            The initial horizontal velocity.

        vy:
            The initial vertical velocity.

        half_side:
            The half side of the Sinai table.

        disc_radius:
            The radius of the disc of the Sinai table and of the discs of the three-disk table.

        cap_radius:
            The radius of the cap of the mushroom.

        width:
            The half width of the stem of the mushroom.

        height:
            The height of the stem of the mushroom.

        spacing:
            The distance between the centers of the discs of the three-disk table.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The table is unknown.

    References:
        - Sinai 1970
        - Bunimovich 2001
        - Gaspard and Rice 1989
        - Datseris and Parlitz 2022

    Examples:
        >>> from skcomplex.systems.physics.nonlinear_oscillators import BilliardsSystem
        >>> type(BilliardsSystem(table='mushroom').prepare().system_.elements[0]).__name__
        'MushroomBilliardElement'
    """

    _horizon = np.arange(401) * 0.05

    _topics = ('events', 'billiard', 'chaos', 'mixed phase space')

    def __init__(
        self,
        *,
        table: str = 'sinai',
        x: float = 0.1,
        y: float = 0.6,
        vx: float = 0.6,
        vy: float = 0.8,
        half_side: float = 1.0,
        disc_radius: float = 0.4,
        cap_radius: float = 1.0,
        width: float = 0.4,
        height: float = 1.0,
        spacing: float = 2.4,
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
        self.table = table
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.half_side = half_side
        self.disc_radius = disc_radius
        self.cap_radius = cap_radius
        self.width = width
        self.height = height
        self.spacing = spacing

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The table is unknown, named in the message.
        """
        super()._check()
        if self.table not in TABLES:
            error_msg = f'The table of {self._get_owner()} is {self.table!r}. Use one of {", ".join(TABLES)}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a particle moving freely on a billiard table."""
        start = {'x': self.x, 'y': self.y, 'vx': self.vx, 'vy': self.vy}
        particle: Element
        if self.table == 'sinai':
            particle = SinaiBilliardElement('particle', **start)
        elif self.table == 'mushroom':
            particle = MushroomBilliardElement('particle', **start)
        else:
            particle = ThreeDiskBilliardElement('particle', **start)
        walls = BilliardTableInteraction(
            'walls',
            target='particle',
            table=self.table,
            half_side=self.half_side,
            radius=self.cap_radius if self.table == 'mushroom' else self.disc_radius,
            width=self.width,
            height=self.height,
            spacing=self.spacing,
        )
        flight = FreeFlightInteraction('flight', target='particle')
        return System(self.label, elements=[particle], interactions=[flight, walls])
