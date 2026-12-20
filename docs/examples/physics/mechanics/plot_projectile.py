"""
# Projectile

A ball thrown at 45 degrees flies along a parabola and lands at the range `v^2 / g`, the farthest any launch angle
reaches. Air drag bends the path into a lopsided arc that falls more steeply than it rose and lands short.
"""

# %%
# The ball is launched at speed 10 without drag and lands after `2 v sin(45°) / g`, about 1.44 time units. The blueprint
# draws the ball with its trail over the whole flight.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.physics.mechanics_mechanics import UniformGravityInteraction
from shared.physics.particles import InertiaInteraction, LinearDragInteraction
from skcomplex.core import systems
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.types import Observable


class ProjectileSystem(systems.BaseSystem):
    """A particle launched under uniform gravity, optionally slowed by linear drag.

    The system has the particle `ball` at the position `(ball.x, ball.y)`, with the height `ball.y`, whose mass the
    interaction `inertia` holds.

    Args:
        speed:
            The launch speed.

        angle:
            The launch angle above the horizon, in degrees.

        mass:
            The mass.

        drag:
            The linear drag coefficient.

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

    References:
        - Newton 1687
    """

    _topics = ('mechanics', 'ode')

    def __init__(
        self,
        *,
        speed: float = 10.0,
        angle: float = 45.0,
        mass: float = 1.0,
        drag: float = 0.0,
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
        self.speed = speed
        self.angle = angle
        self.mass = mass
        self.drag = drag

    def _build_system(self) -> systems.System:
        """Return the system of a particle launched under uniform gravity, optionally slowed by linear drag.

        The drag acts even when its coefficient is zero, so that the horizontal position moves as a state.
        """
        radians = np.radians(self.angle)
        speeds = [round(float(self.speed * trig(radians)), 12) for trig in (np.cos, np.sin)]
        interactions = [
            InertiaInteraction('inertia', target='ball', mass=self.mass),
            UniformGravityInteraction('gravity', target='ball'),
            LinearDragInteraction('drag', target='ball', gamma=self.drag, coordinates=('x', 'y')),
        ]
        return systems.System(
            self.label,
            elements=[Element('ball', values={'x': 0.0, 'y': 0.0, "x'": speeds[0], "y'": speeds[1]})],
            interactions=interactions,
        )


SYSTEM = 'projectile'

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(
        origin='/ball',
        name='flight',
        visual_bounds=rrb.VisualBounds2D(x_range=(-0.5, 10.7), y_range=(-3.2, 0.4)),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = ProjectileSystem(speed=10.0, angle=45.0)
visuals = {'ball': ('bodies', {'positions': ('x', 'y'), 'trail': None})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, visuals=visuals, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=1.44)

# %%
# Parabola and drag
# -----------------
# Without drag the path should lie on the parabola `y = x - g x^2 / v^2` of a 45 degree launch, landing at
# `v^2 / g`. Linear drag shortens the flight, and the paths with larger drag should land closer and fall more
# steeply.

g, speed = 9.81, 10.0
fig, ax = plt.subplots(figsize=(6, 4))
grid = np.linspace(0, speed**2 / g, 200)
ax.plot(grid, grid - g * grid**2 / speed**2, color='black', linewidth=3, alpha=0.3, label='parabola')
for drag in [0.0, 0.3, 1.0]:
    run = ProjectileSystem(speed=speed, angle=45.0, drag=drag).prepare().simulate(horizon=np.arange(301) * 0.005)
    x, y = np.ravel(run.get_values('ball.x')), np.ravel(run.get_values('ball.y'))
    above = y >= 0
    ax.plot(x[above], y[above], label=f'drag = {drag}')
ax.set_xlabel('horizontal distance')
ax.set_ylabel('height')
ax.set_title('Projectile paths with and without drag')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must.

check_system(ProjectileSystem(speed=10.0, angle=45.0))
