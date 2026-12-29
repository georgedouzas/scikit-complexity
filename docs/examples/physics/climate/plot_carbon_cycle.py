"""
# Excitable carbon cycle

Pushed far enough below its steady state, the dissolved carbon of the ocean does not recover at once: the carbonate ion
concentration first collapses, then overshoots to more than twice its steady value in a large excursion before the
ocean returns to rest, like the carbon cycle disruptions recorded in the geological past.
"""

# %%
# The example builds `CarbonCycleSystem` starting at the steady carbonate ion concentration `c = 83.58` with the
# dissolved inorganic carbon lowered to `w = 2050`, and runs for 20 time units. The blueprint shows only `c`, since `w`
# is about 25 times larger and would flatten the excursion.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import hill
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class CarbonCycleInteraction(Interaction):
    """Rothman's balance of carbonate ion and dissolved inorganic carbon in the ocean.

    The carbonate ion concentration `c` and the dissolved inorganic carbon `w` of the target follow `dc/dt = f(c) (mu (1
    - b s(c, c_p) - theta (1 - s(c, c_x)) - nu) + w - w0)` and `dw/dt = mu (1 - b s(c, c_p) + theta (1 - s(c, c_x)) +
    nu) - w + w0`, with the sigmoids `s(c, c*) = c^gamma / (c^gamma + c*^gamma)` of burial and respiration and the
    buffer `f(c) = f0 c^beta / (c^beta + c_f^beta)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the ocean.

        mu:
            The characteristic rate of the carbon fluxes.

        b:
            The strength of the burial of organic carbon.

        theta:
            The strength of the respiration of organic carbon.

        c_x:
            The crossover carbonate concentration of respiration, which sets the excitability.

        c_p:
            The carbonate concentration at which the burial is half its maximum.

        nu:
            The rate of external carbon injection.

        w0:
            The dissolved inorganic carbon at which the input balances the output.

        gamma:
            The steepness of the sigmoids of burial and respiration.

        f0:
            The maximum of the buffer factor.

        c_f:
            The carbonate concentration at which the buffer factor is half its maximum.

        beta:
            The steepness of the buffer factor.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: float = 250.0,
        b: float = 4.0,
        theta: float = 5.0,
        c_x: float = 55.0,
        c_p: float = 110.0,
        nu: float = 0.0,
        w0: float = 2000.0,
        gamma: float = 4.0,
        f0: float = 0.694,
        c_f: float = 43.9,
        beta: float = 1.7,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.b = b
        self.theta = theta
        self.c_x = c_x
        self.c_p = c_p
        self.nu = nu
        self.w0 = w0
        self.gamma = gamma
        self.f0 = f0
        self.c_f = c_f
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the carbonate ion and the dissolved inorganic carbon.

        Args:
            context:
                The namespace of the ocean, the time `t`, and the constants.
        """
        super()._prepare(context)
        c, w, t = (
            context.get_value(f'{self.target}.c'),
            context.get_value(f'{self.target}.w'),
            context.get_value('time'),
        )
        burial = context.get_value('b') * hill(c, context.get_value('c_p'), context.get_value('gamma'))
        respiration = context.get_value('theta') * (1 - hill(c, context.get_value('c_x'), context.get_value('gamma')))
        buffer = context.get_value('f0') * hill(c, context.get_value('c_f'), context.get_value('beta'))
        self.laws_ = [
            DynamicLaw(
                target=c.diff(t),
                rate=buffer
                * (
                    context.get_value('mu') * (1 - burial - respiration - context.get_value('nu'))
                    + w
                    - context.get_value('w0')
                ),
            ),
            DynamicLaw(
                target=w.diff(t),
                rate=context.get_value('mu') * (1 - burial + respiration + context.get_value('nu'))
                - w
                + context.get_value('w0'),
            ),
        ]


class CarbonCycleSystem(BaseSystem):
    """Rothman's excitable carbon cycle.

    A large enough perturbation of the ocean sets off an excursion.

    The carbonate ion concentration `c` and the dissolved inorganic carbon `w`, in μmol kg⁻¹, follow `dc/dt = f(c) (mu
    (1 - b s(c, c_p) - theta (1 - s(c, c_x)) - nu) + w - w0)` and `dw/dt = mu (1 - b s(c, c_p) + theta (1 - s(c, c_x)) +
    nu) - w + w0`, with the sigmoids `s(c, c*) = c^gamma / (c^gamma + c*^gamma)` of burial and respiration and the
    buffer `f(c) = f0 c^beta / (c^beta + c_f^beta)`. The steady state near `c = 83.6` and `w = 2197` is stable, and from
    a dissolved carbon far enough below it the ocean returns only after a large excursion of `c`. The system has the
    concentrations `ocean.c` and `ocean.w`.

    Args:
        c:
            The initial carbonate ion concentration.

        w:
            The initial dissolved inorganic carbon.

        c_x:
            The crossover carbonate concentration of respiration, which sets the excitability.

        nu:
            The rate of external carbon injection.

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
        - Rothman 2019
        - Datseris and Parlitz 2022
    """

    _topics = ('ode', 'excitability', 'carbon cycle', 'mass extinctions')

    def __init__(
        self,
        *,
        c: float = 83.58,
        w: float = 2050.0,
        c_x: float = 55.0,
        nu: float = 0.0,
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
        self.c = c
        self.w = w
        self.c_x = c_x
        self.nu = nu

    def _build_system(self) -> System:
        """Return the system of the ocean and its carbon balance."""
        return System(
            self.label,
            components=[
                Element('ocean', states={'c': self.c, 'w': self.w}),
                CarbonCycleInteraction('carbon', target='ocean', c_x=self.c_x, nu=self.nu),
            ],
        )


SYSTEM = 'carbon_cycle'

carbonate = rrb.TimeSeriesView(
    origin='/ocean/c',
    name='carbonate ion',
    axis_x=rrb.TimeAxis(
        view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
    ),
)
blueprint = rrb.Blueprint(
    carbonate,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = CarbonCycleSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=2)
trajectory = system.prepare().simulate(horizon=np.arange(401) * 0.05, observers=[observer])

# %%
# A threshold for the excursion
# -----------------------------
# Excitability means that the response is not proportional to the perturbation. Lowering the initial dissolved carbon
# by increasing amounts, the peak of the carbonate ion concentration should stay near its steady value for small
# perturbations and jump to a large excursion once the perturbation crosses a threshold.

starts = np.linspace(2050.0, 2190.0, 29)
peaks = []
fig, (runs, response) = plt.subplots(1, 2, figsize=(10, 4))
for w0 in starts:
    run = CarbonCycleSystem(w=w0).prepare().simulate(horizon=np.arange(401) * 0.05)
    peaks.append(run.get_values('ocean.c').max())
    if w0 in starts[::7]:
        runs.plot(run.times, run.get_values('ocean.c'), linewidth=1, label=f'w0 = {w0:.0f}')
runs.set_xlabel('time')
runs.set_ylabel('carbonate ion c (μmol/kg)')
runs.set_title('Small and large perturbations')
runs.legend()
response.plot(2197 - starts, peaks, 'o-', markersize=3)
response.set_xlabel('initial deficit of dissolved carbon 2197 - w0')
response.set_ylabel('peak carbonate ion c')
response.set_title('The excursion switches on at a threshold')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a small loss of dissolved carbon decays while a
# larger one sets off a large excursion.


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


check_system(CarbonCycleSystem())
small = _run_default(CarbonCycleSystem(w=2150.0), until=20.0, dt=0.1)
large = _run_default(CarbonCycleSystem(w=2050.0), until=20.0, dt=0.1)
for excursion in (small, large):
    final = [excursion.get_values('ocean.c')[-1], excursion.get_values('ocean.w')[-1]]
    assert np.allclose(final, [83.58, 2197.37], atol=0.1)
assert np.ptp(small.get_values('ocean.c')) < 20.0
assert np.ptp(large.get_values('ocean.c')) > 100.0
