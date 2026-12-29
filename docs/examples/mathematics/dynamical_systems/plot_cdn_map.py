"""
# Cascais-Dilão-Noronha map

The Gaussian map `x' = exp(-alpha² x²) + β` of a nonlinear circuit grows more complex as the shift `β` falls, and then
simpler again: period doubling into chaos is followed by reverse period doubling back to a fixed point.
"""

# %%
# The map iterates 200 steps at `alpha = 2.8` and `β = -0.5`, inside the chaotic window, and the system logs `x` as a
# time series. The orbit diagram over `β` is logged once as points, and the blueprint puts it first.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import exp

from shared.checks import check_system
from shared.general.dynamics import DynamicalSystem
from shared.general.dynamics.types import Equations
from skcomplex.analysis import lyapunov
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.experiments import orbit_diagram
from skcomplex.types import Observable


class CDNMapSystem(DynamicalSystem):
    """The Cascais-Dilão-Noronha Gaussian map `x' = exp(-alpha² x²) + β`.

    The map acts on an interval.

    For `alpha = 2.8` the map is chaotic over most of `β` between about -0.8 and -0.25, with periodic windows, and its
    complexity rises and falls again with `β` through period doubling and reverse period doubling, as in the bifurcation
    diagram and the topological entropy of Dilão (2023, Fig. 3.17). Dilão's Exercises 3.4 and 3.5 write the exponent as
    `-alpha² x² / 2π`, the same family with `alpha` scaled by `√(2π)`. The system has the state `map.x`.

    Args:
        x:
            The initial value.

        alpha:
            The steepness of the Gaussian.

        beta:
            The shift of the Gaussian.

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
        - Cascais, Dilão, and Noronha da Costa 1983
        - Dilão 2023
    """

    _topics = ('chaos', 'discrete map', 'interval map', 'period doubling', 'reverse bifurcations')

    def __init__(
        self,
        *,
        x: float = 0.1,
        alpha: float = 2.8,
        beta: float = -0.5,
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
            element='map',
            time='discrete',
            label=label,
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
        self.alpha = alpha
        self.beta = beta

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state."""
        return {
            'x': self.x,
        }

    def _get_constants(self) -> dict[str, object]:
        """Return the constants of the equations."""
        return {
            'alpha': self.alpha,
            'beta': self.beta,
        }

    def _get_equations(self) -> Equations:
        """Return the Cascais-Dilão-Noronha Gaussian map `x' = exp(-alpha² x²) + β`."""
        return {
            'x': lambda s: exp(-(s.get_value('alpha') ** 2) * s.get_value('map.x') ** 2) + s.get_value('beta'),
        }


SYSTEM = 'cdn_map'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(
            origin='/orbit_diagram',
            name='orbit diagram',
            visual_bounds=rrb.VisualBounds2D(x_range=[-102, 2], y_range=[-102, 52]),
        ),
        rrb.TimeSeriesView(origin='/map', name='x at β = -0.5', axis_x=whole_run),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CDNMapSystem().prepare().simulate(horizon=np.arange(201), observers=[observer])
shifts = np.linspace(-1.0, 0.0, 400)
diagram = orbit_diagram(CDNMapSystem(), 'beta', shifts, 'map.x', transient=500, keep=100)
points = np.array(
    [(100 * beta, -100 * x) for beta, values in zip(shifts, diagram.points, strict=True) for x in values],
)
observer.recording_.log('orbit_diagram', rr.Points2D(points, radii=0.12, colors=[90, 170, 255]), static=True)
observer.recording_.flush()

# %%
# Lyapunov exponent
# -----------------
# The Lyapunov exponent should be positive over most of `β` between about -0.8 and -0.25, the chaotic band of Dilão's
# Fig. 3.17, with dips below 0 in the periodic windows, and negative outside it.

sample = np.linspace(-1.0, 0.0, 101)
exponents = [
    lyapunov(
        CDNMapSystem(),
        kind_params={'until': 3000, 'constants': {'equations.beta': beta}},
    ).exponents[0]
    for beta in sample
]
fig, (orbits, exponent_axes) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
orbits.plot(points[:, 0] / 100, -points[:, 1] / 100, ',', color='C0')
orbits.set_ylabel('long-run x')
orbits.set_title('Orbit diagram and Lyapunov exponent at alpha = 2.8')
exponent_axes.plot(sample, exponents, color='C3')
exponent_axes.axhline(0, color='black', linestyle=':')
exponent_axes.set_xlabel('shift β')
exponent_axes.set_ylabel('Lyapunov exponent')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Gaussian map is chaotic at `beta = -0.5` and
# periodic at `beta = -0.1`.

check_system(CDNMapSystem())

# Check that the Gaussian map at `alpha = 2.8` has a positive exponent at `β = -0.5` and a negative one at -0.1.
chaotic = lyapunov(CDNMapSystem(beta=-0.5), kind_params={'until': 10000}).exponents[0]
periodic = lyapunov(CDNMapSystem(beta=-0.1), kind_params={'until': 10000}).exponents[0]
assert chaotic > 0.3
assert periodic < -0.5
