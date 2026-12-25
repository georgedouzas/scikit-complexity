"""
# Three-way fate decision

Cells descend the compactified elliptic umbilic, the minimal landscape of a decision among three fates. Without a
signal cells near the centre split among three attractors, and a drifting signal crosses a fold curve, where fates
disappear and their cells switch to the one that remains.
"""

# %%
# The example builds `ThreeWayFateDecisionSystem` with thirty cells near the centre and no signal, and the observer
# saves every frame with the default blueprint, whose primary view is the time series of the cell states.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state


class FateLandscapeElement(Element):
    """Cells with a state `(x, y)` on a landscape of three fates.

    Args:
        label:
            The label of the cell or of the group of cells.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float | Array = 0.0,
        y: float | Array = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.y = y


class EllipticUmbilicInteraction(Interaction):
    """Gradient descent of cells on the compactified elliptic umbilic, a landscape of three fates.

    It is the minimal landscape of a decision among three fates.
    The state `(x, y)` descends the potential `f = x^4 + y^4 + x^3 - 2 x y^2 + a (x^2 + y^2) + theta1 x + theta2 y` of
    Rand et al. (2021, figure 5D), `dx/dt = -df/dx` and `dy/dt = -df/dy`. The signals `theta1` and `theta2` change
    in time at the rates `v1` and `v2`, and the sign of `a` makes the central rest point an attractor or a repellor.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the cells, whose values are `x` and `y`.

        a:
            The curvature of the potential at the centre.

        theta1:
            The first signal at the start.

        theta2:
            The second signal at the start.

        v1:
            The rate of change of the first signal.

        v2:
            The rate of change of the second signal.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: float = -0.2,
        theta1: float = 0.0,
        theta2: float = 0.0,
        v1: float = 0.0,
        v2: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.theta1 = theta1
        self.theta2 = theta2
        self.v1 = v1
        self.v2 = v2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the gradient descent of the potential under the drifting signals.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, p = context.target, context
        theta1, theta2 = p.theta1 + p.v1 * context.t, p.theta2 + p.v2 * context.t
        self.laws_ = [
            DynamicLaw(target=s.x, rate=-(4 * s.x**3 + 3 * s.x**2 - 2 * s.y**2 + 2 * p.a * s.x + theta1)),
            DynamicLaw(target=s.y, rate=-(4 * s.y**3 - 4 * s.x * s.y + 2 * p.a * s.y + theta2)),
        ]


class ThreeWayFateDecisionSystem(BaseSystem):
    """Cells that choose among three fates on a compactified elliptic umbilic.

    The landscape is the one of Rand et al.

    Every cell descends the potential `x^4 + y^4 + x^3 - 2 x y^2 + a (x^2 + y^2) + theta1 x + theta2 y`. With `a < 0`
    and no signal the centre is a repellor and three attractors, the fates, lie around it, separated by three saddles,
    so cells that start near the centre split among the three fates. Signals that drift at the rates `v1` and `v2` move
    the system across the fold curves of its parameter space, where a fate disappears and its cells switch to another.
    The system has the states `cells.x` and `cells.y`.

    Args:
        cells:
            The number of cells.

        a:
            The curvature of the potential at the centre.

        theta1:
            The first signal at the start.

        theta2:
            The second signal at the start.

        v1:
            The rate of change of the first signal.

        v2:
            The rate of change of the second signal.

        spread:
            The half-width of the uniform initial states around the centre.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial states.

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
        - Rand et al. 2021
    """

    _topics = ('cell fate', 'morse-smale', 'elliptic umbilic', 'landscape', 'ode')

    def __init__(
        self,
        *,
        cells: int = 30,
        a: float = -0.2,
        theta1: float = 0.0,
        theta2: float = 0.0,
        v1: float = 0.0,
        v2: float = 0.0,
        spread: float = 0.6,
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
        self.cells = cells
        self.a = a
        self.theta1 = theta1
        self.theta2 = theta2
        self.v1 = v1
        self.v2 = v2
        self.spread = spread

    def _build_system(self) -> System:
        """Return cells that choose among three fates on a compactified elliptic umbilic."""
        rng = check_random_state(self.random_state)
        start = rng.uniform(-self.spread, self.spread, (2, self.cells))
        return System(
            self.label,
            elements=[
                FateLandscapeElement(
                    'cells',
                    x=start[0],
                    y=start[1],
                    n_members=self.cells,
                ),
            ],
            interactions=[
                EllipticUmbilicInteraction(
                    'descent',
                    target='cells',
                    a=self.a,
                    theta1=self.theta1,
                    theta2=self.theta2,
                    v1=self.v1,
                    v2=self.v2,
                ),
            ],
        )


SYSTEM = 'three_way_fate_decision'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    ThreeWayFateDecisionSystem(random_state=0).prepare().simulate(horizon=np.arange(201) * 0.2, observers=[observer])
)

# %%
# Landscape and decisions
# -----------------------
# The cells should end in the three minima of the potential, and under a drifting signal `theta1` in only one.

grid = np.linspace(-1.5, 1.5, 200)
x, y = np.meshgrid(grid, grid)
potential = x**4 + y**4 + x**3 - 2 * x * y**2 - 0.2 * (x**2 + y**2)
drifted = ThreeWayFateDecisionSystem(v1=0.05, random_state=0).prepare().simulate(horizon=np.arange(201) * 0.2)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.contour(x, y, potential, levels=30, cmap='Greys')
ax.plot(trajectory.get_values('cells.x'), trajectory.get_values('cells.y'), color='tab:blue', lw=0.5)
ax.plot(
    trajectory.get_values('cells.x')[-1],
    trajectory.get_values('cells.y')[-1],
    'o',
    color='tab:blue',
    label='no signal',
)
ax.plot(
    drifted.get_values('cells.x')[-1],
    drifted.get_values('cells.y')[-1],
    's',
    color='tab:red',
    label='drifting signal',
)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Three fates, and one left after the signal')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the cells split among three fates until a signal removes
# two.


def _fates(trajectory) -> np.ndarray:
    """Return the distinct final states of the cells, rounded."""
    final = np.c_[trajectory.get_values('cells.x')[-1], trajectory.get_values('cells.y')[-1]]
    return np.unique(np.round(final, 2), axis=0)


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, random_state).prepare().simulate(_horizon(until, dt))


check_system(ThreeWayFateDecisionSystem(random_state=0))

# Test the elliptic umbilic: three attractors without signal, and one after a signal crosses the fold curves.
assert len(_fates(_run_until(ThreeWayFateDecisionSystem(random_state=0), 40, dt=0.5))) == 3
assert len(_fates(_run_until(ThreeWayFateDecisionSystem(v1=0.05, random_state=0), 40, dt=0.5))) == 1
