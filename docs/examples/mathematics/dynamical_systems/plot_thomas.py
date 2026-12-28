"""
# Thomas cyclically symmetric attractor

The orbit wanders through a chain of rounded cells that repeat under the cyclic swap of `x`, `y`, and `z`, the strange
attractor of Thomas's flow `x' = -a x + sin y` at the damping `a = 0.18`.
"""

# %%
# The flow runs for 500 time units, and the system logs its three states as time series. After the run, the whole
# orbit is logged once more as a line in three dimensions, and the blueprint puts that view first, as the primary view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import sin

from shared.checks import check_system
from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class ThomasInteraction(Interaction):
    """The laws of the Thomas flow `x' = -a x + sin y` with its cyclic permutations.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose states `x`, `y`, and `z` the flow moves.

        a:
            The damping of every coordinate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'thomas',
        a: float = 0.18,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y, z = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.y'),
            context.get_value(f'{self.target}.z'),
        )
        a = context.get_value('a')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=x, rate=-a * x + sin(y)),
            DynamicLaw(target=y, rate=-a * y + sin(z)),
            DynamicLaw(target=z, rate=-a * z + sin(x)),
        ]


class ThomasSystem(BaseSystem):
    """The Thomas flow `x' = -a x + sin y` with its cyclic permutations.

    The flow is chaotic for `a = 0.18`.

    The flow is symmetric under the cyclic permutation of its coordinates. As the damping `a` falls the fixed points
    give way to limit cycles and then to chaos, and at `a = 0` the orbits wander through a lattice of cells, Thomas's
    labyrinth chaos (Dilão 2023, Exercise 3.23). The system has the states `thomas.x`, `thomas.y`, and `thomas.z`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        z:
            The initial third coordinate.

        a:
            The damping of every coordinate.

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

    References:
        - Thomas 1999
        - Dilão 2023
    """

    _topics = ('chaos', 'ode', 'cyclic symmetry', 'strange attractor')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.0,
        z: float = 0.0,
        a: float = 0.18,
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
        self.x = x
        self.y = y
        self.z = z
        self.a = a

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            components=[
                Element('thomas', values={'x': self.x, 'y': self.y, 'z': self.z}),
                ThomasInteraction('flow', target='thomas', a=self.a),
            ],
        )


SYSTEM = 'thomas'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', line_grid=False),
        rrb.TimeSeriesView(origin='/thomas', name='x, y, z', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=20)
trajectory = ThomasSystem().prepare().simulate(horizon=np.arange(5001) * 0.1, observers=[observer])
points = np.column_stack([trajectory.get_values(f'thomas.{state}') for state in 'xyz'])[200:]
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.01, colors=[120, 200, 120]), static=True)
observer.recording_.flush()

# %%
# Damping and chaos
# -----------------
# As the damping `a` falls, the stable fixed point gives way to limit cycles and then to chaos, so the largest Lyapunov
# exponent should stay at or below 0 for strong damping and turn positive below about `a = 0.2`.

dampings = np.linspace(0.12, 0.32, 11)
largest = [
    lyapunov(
        ThomasSystem(),
        kind_params={'until': 1000, 'constants': {'flow.a': a}},
    ).exponents[0]
    for a in dampings
]
fig, (orbit, exponent_axes) = plt.subplots(1, 2, figsize=(10, 4))
orbit.plot(points[:, 0], points[:, 1], linewidth=0.3)
orbit.set_xlabel('x')
orbit.set_ylabel('y')
orbit.set_title('Projection of the attractor at a = 0.18')
exponent_axes.plot(dampings, largest, 'o-')
exponent_axes.axhline(0, color='black', linestyle=':')
exponent_axes.set_xlabel('damping a')
exponent_axes.set_ylabel('largest Lyapunov exponent')
exponent_axes.set_title('Chaos below a ≈ 0.2')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Thomas flow has a positive and a zero Lyapunov
# exponent.

check_system(ThomasSystem())

# Check that the Thomas flow has a positive and a zero exponent at Dilão's constants.
exponents = lyapunov(ThomasSystem(), kind_params={'until': 1000}).exponents
assert exponents[0] > 0.01
assert abs(exponents[1]) < 0.01
assert exponents[2] < 0
