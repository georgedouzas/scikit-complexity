"""
# Lorenz-96

A small kick to one site of the ring spreads to all twenty sites, and the steady state breaks into chaotic waves that
travel around the latitude circle, from site to site.
"""

# %%
# The example builds `Lorenz96System` with 20 sites and the forcing `F = 8`, with the first site displaced by
# 0.01 from the steady state, and runs for 30 time units. The blueprint shows three sites of the ring in one time series
# view, hiding the other seventeen.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import SR, vector

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class Lorenz96Element(Element):
    """Ring of Lorenz-96 sites around a latitude circle, with the values `x` of all sites.

    Args:
        label:
            The label of the ring.

        x:
            The initial values of all sites.
    """

    def __init__(self, label: str, *, x: npt.ArrayLike = 8.0) -> None:
        super().__init__(label)
        self.x = x


class Lorenz96Interaction(Interaction):
    """Advection, damping, and forcing of the sites of a Lorenz-96 ring.

    Every site follows `dx_i/dt = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + F`, with the indices taken around the ring.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the ring, whose value `x` holds every site.

        F:
            The constant forcing.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, F: float = 8.0) -> None:
        super().__init__(label)
        self.target = target
        self.F = F

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the values of all sites.

        Args:
            context:
                The namespace of the ring, the time `t`, and the forcing.
        """
        super()._prepare(context)
        x = context.target.x
        n_sites = len(x)
        rates = [(x[(i + 1) % n_sites] - x[i - 2]) * x[i - 1] - x[i] + context.F for i in range(n_sites)]
        self.laws_ = [RateLaw(x, vector(SR, rates))]


class Lorenz96System(BaseSystem):
    """Lorenz-96 on a ring of sites around a latitude circle.

    Every site follows `dx_i/dt = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + F`.

    The sites start at the steady state `F`, and the first one is displaced by `perturbation`. For `F = 8` the steady
    state is unstable and the ring is chaotic. The system has the values `ring.x` of all sites.

    Args:
        n_sites:
            The number of sites, at least 4, the dimension of the state `x`.

        F:
            The constant forcing.

        perturbation:
            The displacement of the first site from the steady state.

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
        - Lorenz 1996
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'atmosphere', 'spatiotemporal chaos', 'data assimilation')

    def __init__(
        self,
        *,
        n_sites: int = 20,
        F: float = 8.0,
        perturbation: float = 0.01,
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
        self.n_sites = n_sites
        self.F = F
        self.perturbation = perturbation

    def _build_system(self) -> System:
        """Return the system of a ring of sites, at the steady state but for the first one."""
        values = np.full(self.n_sites, float(self.F))
        values[0] += self.perturbation
        return System(
            self.label,
            elements=[Lorenz96Element('ring', x=values)],
            interactions=[Lorenz96Interaction('advection', target='ring', F=self.F)],
            space=ContinuousSpace(n_dim=self.n_sites),
        )


SYSTEM = 'lorenz96'

shown = [site in (0, 7, 14) for site in range(20)]
sites = rrb.TimeSeriesView(
    origin='/ring/x',
    name='sites 0, 7, and 14',
    overrides={'ring/x': rr.SeriesLines.from_fields(visible_series=shown, widths=2.0)},
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
    plot_legend=rrb.PlotLegend(visible=False),
)
blueprint = rrb.Blueprint(
    sites,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = Lorenz96System()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=3)
trajectory = system.prepare().simulate(observers=[observer], horizon=30)

# %%
# Space-time diagram of the waves
# -------------------------------
# Drawn against site and time, the values should show the perturbation spreading from site 0 to the whole ring, then
# tilted stripes of travelling waves. The lagged correlation between neighbouring sites should peak away from zero lag,
# at the time a wave takes to travel from one site to the next.

x = trajectory.get_values('ring.x')
times = trajectory.times
late = x[times > 10] - x[times > 10].mean()
lags = np.arange(-20, 21)
correlation = [
    np.mean([np.corrcoef(np.roll(late[:, i], lag), late[:, (i + 1) % 20])[0, 1] for i in range(20)]) for lag in lags
]
fig, (diagram, travel) = plt.subplots(1, 2, figsize=(10, 4))
image = diagram.imshow(x.T, aspect='auto', origin='lower', extent=(0, times[-1], -0.5, 19.5), cmap='RdBu_r')
fig.colorbar(image, ax=diagram, label='x')
diagram.set_xlabel('time')
diagram.set_ylabel('site')
diagram.set_title('Spreading and travelling waves')
travel.plot(lags * 0.05, correlation, 'o-', markersize=3)
travel.axvline(0.0, color='gray', linewidth=0.8)
travel.set_xlabel('time lag between site i and site i + 1')
travel.set_ylabel('correlation')
travel.set_title('Neighbouring sites repeat each other with a lag')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and its uniform state `F` is kept exactly while a small
# perturbation of it grows.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _run_default(system, until, dt, solver=None, observables=()):
    """Return a seeded run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto').prepare()
    settings = {'observables': observables} if observables else {}
    if components.random_state is None:
        settings['random_state'] = 0
    return components.set_params(**settings).prepare().simulate(_horizon(until, dt))


check_system(Lorenz96System())
steady = _run_default(Lorenz96System(n_sites=8, perturbation=0.0), until=2.0, dt=0.5).get_values('ring.x')
assert np.allclose(steady, 8.0)
perturbed = _run_default(Lorenz96System(n_sites=8), until=5.0, dt=0.5).get_values('ring.x')
assert np.abs(perturbed[-1] - 8.0).max() > 1.0
