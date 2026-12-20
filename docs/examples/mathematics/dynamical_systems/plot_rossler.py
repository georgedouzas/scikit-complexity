"""
# Rössler

The trajectory spirals out from the centre of the `x, y` plane, is lifted in a sudden spike of `z`, and is reinjected
near the centre: one band that is stretched and folded over itself at every turn, the simplest strange attractor.
Weakly coupled copies with slightly different frequencies keep their chaotic amplitudes but lock their phases.
"""

# %%
# The system logs its three states as time series. After the run, the whole trajectory is logged once more as a line in
# three dimensions, and the blueprint puts that view of the attractor first, as the primary view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.signal import find_peaks

from shared.checks import check_system, expect_error
from shared.mathematics.flows import RosslerInteraction
from skcomplex.core.analysis import lyapunov, spectrum
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend, NumbaBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

PAIR = 2


class DiffusiveCouplingInteraction(Interaction):
    """Diffusive coupling of a state of one element to the same state of another.

    The coupling is `x_t' += k (x_s - x_t)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        source:
            The path of the element whose state the coupling reads.

        target:
            The path of the element whose state the coupling changes.

        state:
            The name of the coupled state.

        k:
            The coupling strength.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        state: str = 'y',
        k: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.state = state
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `k (x_s - x_t)` of the state of the target.

        Args:
            context:
                The namespace of the source, the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = getattr(context.target, self.state)
        self.laws_ = [RateLaw(x.diff(context.t), context.k * (getattr(context.source, self.state) - x))]


class RosslerSystem(BaseSystem):
    """The Rössler system, one chaotic flow or copies of it coupled on a ring.

    It is a chaotic flow with one folded band for its standard parameters. One flow, `n_oscillators=1`, has the states
    `rossler.x`, `rossler.y`, and `rossler.z`.

    Copies of the flow on a ring, `n_oscillators` above 1, are diffusively coupled through their second coordinate.
    Copy `i` follows `x' = -ω_i y - z`, `y' = ω_i x + a y + k sum_j (y_j - y_i)`, and `z' = b + z (x - c)`, summed over
    its neighbours on the ring, with the frequencies `ω_i` spread evenly over `1 ± mismatch`. Two copies pass from no
    synchronization to chaotic phase synchronization as `k` grows. Identical copies, with no mismatch, synchronize
    completely when every nonzero eigenvalue of the ring's Laplacian times `k` falls where the master stability function
    is negative. The copies have the states `rossler_<i>.x`, `rossler_<i>.y`, and `rossler_<i>.z`, start at `x` and `y`
    drawn uniformly in `[-1, 1]` from `random_state` and at `z`, and run well to 100 at a step of 0.1.

    Args:
        x:
            The initial first coordinate of one flow.

        y:
            The initial second coordinate of one flow.

        z:
            The initial third coordinate.

        a:
            The feedback of the second coordinate on itself.

        b:
            The constant drive of the third coordinate.

        c:
            The threshold of the third coordinate's growth.

        n_oscillators:
            The number of copies of the flow, 1 for one flow.

        k:
            The strength of the coupling of the copies.

        mismatch:
            The half width of the interval of natural frequencies of the copies around 1.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial states of the copies.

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
        - Rössler 1976
        - Pecora and Carroll 1998
        - Arenas et al. 2008
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'strange attractor', 'synchronization', 'master stability function', 'networks')

    def __init__(
        self,
        *,
        x: float = 1.0,
        y: float = 1.0,
        z: float = 1.0,
        a: float = 0.2,
        b: float = 0.2,
        c: float = 5.7,
        n_oscillators: int = 1,
        k: float = 0.04,
        mismatch: float = 0.02,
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
        self.b = b
        self.c = c
        self.n_oscillators = n_oscillators
        self.k = k
        self.mismatch = mismatch

    def _check(self) -> None:
        """Raise an error for a number of copies below 1.

        Raises:
            ValidationError:
                The number of copies is below 1.
        """
        super()._check()
        if self.n_oscillators < 1:
            error_msg = f'RosslerSystem {self.label!r}: n_oscillators must be at least 1, not {self.n_oscillators!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of one flow, or of its copies coupled on a ring."""
        if self.n_oscillators == 1:
            return System(
                self.label,
                elements=[Element('rossler', values={'x': self.x, 'y': self.y, 'z': self.z})],
                interactions=[RosslerInteraction('flow', target='rossler', a=self.a, b=self.b, c=self.c)],
            )
        return self._get_ring()

    def _get_ring(self) -> System:
        """Return the copies of the flow on a ring, coupled through their second coordinate."""
        count = self.n_oscillators
        omegas = np.linspace(1 - self.mismatch, 1 + self.mismatch, count)
        starts = check_random_state(self.random_state).uniform(-1.0, 1.0, (count, 2))
        copies = [
            Element(
                f'rossler_{index}',
                values={'x': float(starts[index, 0]), 'y': float(starts[index, 1]), 'z': self.z},
            )
            for index in range(count)
        ]
        flows: list[Interaction] = [
            RosslerInteraction(
                f'flow_{index}',
                target=f'rossler_{index}',
                omega=round(float(omegas[index]), 12),
                a=self.a,
                b=self.b,
                c=self.c,
            )
            for index in range(count)
        ]
        links = [(index, index + 1) for index in range(count - 1)]
        if count > PAIR:
            links.append((count - 1, 0))
        couplings = [
            DiffusiveCouplingInteraction(
                f'coupling_{source}_{target}',
                source=f'rossler_{source}',
                target=f'rossler_{target}',
                k=self.k,
            )
            for first, second in links
            for source, target in ((first, second), (second, first))
        ]
        return System(self.label, elements=copies, interactions=[*flows, *couplings])


SYSTEM = 'rossler'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
camera = rrb.EyeControls3D(position=(0.0, -42.0, 18.0), look_target=(1.0, 0.0, 7.0), eye_up=(0.0, 0.0, 1.0))
blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial3DView(origin='/attractor', name='attractor', eye_controls=camera, line_grid=False),
        rrb.TimeSeriesView(
            origin='/rossler',
            name='x, y, z',
            axis_x=whole_run,
            defaults=[rr.SeriesLines.from_fields(widths=1.5)],
        ),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=25)
trajectory = RosslerSystem().prepare().simulate(observers=[observer], horizon=np.arange(6001) * 0.05)
points = np.column_stack([trajectory.get_values(f'rossler.{state}') for state in 'xyz'])[400:]
observer.recording_.log('attractor', rr.LineStrips3D([points], radii=0.06, colors=[255, 170, 40]), static=True)
observer.recording_.flush()

# %%
# Return map of the maxima and spectrum
# -------------------------------------
# Over a longer run of 3000 time units, each maximum of `x` should be almost a function of the previous one, a
# single-humped curve like the logistic map, which is how the fold of the band makes the flow chaotic. The power
# spectrum of `x` should keep a sharp peak at the mean rotation frequency near 1 / 6 above a broad chaotic background.

x = RosslerSystem().prepare().simulate(horizon=np.arange(60001) * 0.05).get_values('rossler.x')[400:]
maxima = x[find_peaks(x)[0]]
power = spectrum(x, kind_params={'dt': 0.05})
frequencies, density = power.frequencies, power.power[0]
fig, (returns, power) = plt.subplots(1, 2, figsize=(10, 4))
returns.plot(maxima[:-1], maxima[1:], '.', markersize=5)
returns.set_xlabel('maximum $x_n$')
returns.set_ylabel('next maximum $x_{n+1}$')
returns.set_title(f'Return map of {len(maxima)} maxima of x')
power.semilogy(frequencies, density)
power.axvline(1 / 6, color='black', linestyle=':', label='frequency 1 / 6')
power.set_xlim(0, 1)
power.set_ylim(density[frequencies < 1].min() / 2, 5 * density.max())
power.set_xlabel('frequency')
power.set_ylabel('power')
power.set_title('A sharp peak over a chaotic background')
power.legend()
fig.tight_layout()
plt.show()


# %%
# Phase synchronization of coupled copies
# ---------------------------------------
# Two copies with the frequencies `1 ± 0.02`, coupled through their second coordinate with the strength `k`, keep their
# chaotic amplitudes. The phase of each copy is the angle `atan2(y, x)` of its rotation in the `x, y` plane. Without
# coupling the phase difference should drift by about `2 * 0.02` per unit time, and above the threshold of phase
# synchronization, near `k = 0.04`, it should stay bounded within a fraction of a turn.

fig, ax = plt.subplots(figsize=(6, 4))
for coupling in [0.0, 0.02, 0.06]:
    pair = RosslerSystem(n_oscillators=2, k=coupling, mismatch=0.02, random_state=0)
    run = pair.prepare().simulate(horizon=np.arange(5001) * 0.1)
    phases = [
        np.unwrap(np.arctan2(np.ravel(run.get_values(f'{name}.y')), np.ravel(run.get_values(f'{name}.x'))))
        for name in ('rossler_0', 'rossler_1')
    ]
    ax.plot(run.times, (phases[1] - phases[0]) / (2 * np.pi), label=f'k = {coupling}')
ax.set_xlabel('time')
ax.set_ylabel('phase difference (turns)')
ax.set_title('Phase locking of two chaotic copies')
ax.legend()
plt.show()


# %%
# Master stability function
# -------------------------
# Identical copies coupled through `x` on a network synchronise when every nonzero eigenvalue of the Laplacian, times
# the coupling strength, gives a value `alpha` where the master stability function, the largest Lyapunov exponent of
# the differences between the copies, is negative. The kind `'master-stability'` of `lyapunov` computes it. As in
# figure 10.4 of Datseris and Parlitz (2022), it should be positive at `alpha = 0`, where the copies separate as the
# chaotic flow does, negative on a bounded interval from about 0.2 to about 4, and positive again beyond it, where a
# strong coupling desynchronises the copies.

alphas = np.linspace(0.0, 6.0, 31)
settings = {'coupling': ['rossler.x'], 'alphas': alphas, 'until': 200, 'transient': 20}
master = lyapunov(RosslerSystem(), kind='master-stability', kind_params=settings)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(master.alphas, master.exponents, 'o-', markersize=4)
ax.axhline(0.0, color='black', linewidth=0.5)
ax.fill_between(master.alphas, master.exponents, 0.0, where=master.exponents < 0, alpha=0.2, label='synchronises')
ax.set_xlabel(r'$\alpha$, coupling times Laplacian eigenvalue')
ax.set_ylabel('largest exponent of the differences')
ax.set_title('Master stability function, coupling through x')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Rössler flow runs on the Numba backend and its
# strongly coupled copies synchronize.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(RosslerSystem())

# Check that the Rössler system given the Numba backend runs on it, with the trajectory of the default backend.
system = RosslerSystem(backend=NumbaBackend(), random_state=0).prepare()
assert isinstance(system.backend_, NumbaBackend)
assert 'backend' in system.get_params()
numba = system.simulate(horizon=5.0).get_values('rossler.x')
np.testing.assert_allclose(
    numba,
    RosslerSystem(random_state=0).prepare().simulate(horizon=5.0).get_values('rossler.x'),
    rtol=1e-06,
    atol=0.0,
)

# Check that identical Rössler copies coupled strongly through their second coordinate synchronize completely.
for k, synchronized in [(0.5, True), (0.0, False)]:
    system = RosslerSystem(n_oscillators=2, k=k, mismatch=0.0, random_state=0, solver=ScipyODESolver(rtol=1e-8))
    trajectory = system.prepare().simulate(horizon=_horizon(80, 0.5))
    first, second = (np.asarray(trajectory.get_values(name), dtype=float) for name in ('rossler_0.x', 'rossler_1.x'))
    assert (np.abs(first - second)[-20:].max() < 1e-4) == synchronized

# Check that a ring without copies raises an error that names the system and the number of copies.
with expect_error(ValidationError, 'n_oscillators'):
    RosslerSystem(n_oscillators=0).prepare()
