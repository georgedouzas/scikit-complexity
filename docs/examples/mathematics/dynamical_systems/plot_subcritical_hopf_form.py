"""
# Subcritical Hopf form

The parameter `alpha` returns to -0.1 three times, and the system answers with large oscillations, with none, and with
large oscillations again. At this value the focus and the limit cycle are both stable, and the system stays on the
attractor it had before, a hysteresis loop.
"""

# %%
# The run starts on the limit cycle at `alpha = -0.1`. The schedule then lowers `alpha` to -0.35, below the fold of the
# cycle at `-1 / (4 gamma) = -0.25`, so the oscillation dies. Back at -0.1 the focus holds. Raising `alpha` to 0.3
# destabilizes the focus and the oscillation grows back, and back at -0.1 it stays. The default blueprint shows `x`
# and `y` as time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class SubcriticalHopfFormInteraction(Interaction):
    """The laws of the subcritical Hopf normal form of the amplitude `z = x + iy`.

    The amplitude follows `z' = (alpha + iω) z + (1 + iq) |z|² z - (gamma + is) |z|⁴ z`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose real part `x` and imaginary part `y` the form moves.

        alpha:
            The bifurcation parameter `alpha`, the linear growth rate.

        omega:
            The angular frequency `ω` at small amplitude.

        q:
            The nonlinear frequency shift `q` of the cubic term.

        gamma:
            The stabilizing quintic coefficient `gamma`, positive.

        s:
            The nonlinear frequency shift `s` of the quintic term.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        alpha: float = -0.1,
        omega: float = 1.0,
        q: float = 0.0,
        gamma: float = 1.0,
        s: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.alpha = alpha
        self.omega = omega
        self.q = q
        self.gamma = gamma
        self.s = s

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the real and the imaginary part of the amplitude as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, y = context.target.x, context.target.y
        radius = x**2 + y**2
        real = context.alpha + radius - context.gamma * radius**2
        imaginary = context.omega + context.q * radius - context.s * radius**2
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=x, rate=real * x - imaginary * y),
            DynamicLaw(target=y, rate=imaginary * x + real * y),
        ]


class SubcriticalHopfFormSystem(BaseSystem):
    """The subcritical Hopf normal form.

    A stable focus coexists with a stable limit cycle.

    The complex amplitude `z = x + iy` follows `z' = (alpha + iω) z + (1 + iq) |z|² z - (gamma + is) |z|⁴ z`, so its
    modulus follows `r' = alpha r + r³ - gamma r⁵`. The focus `z = 0` is stable for `alpha < 0`. The stable limit cycle
    of radius `r² = (1 + √(1 + 4 alpha gamma)) / (2 gamma)` exists for `alpha > -1 / (4 gamma)`, and an unstable cycle
    separates the two attractors while `alpha < 0`. A slow sweep of `alpha` up and down therefore jumps to the cycle at
    `alpha = 0` and falls back to the focus at `alpha = -1 / (4 gamma)`, a hysteresis loop. The system has the states
    `form.x` and `form.y`, and the parameters of the interaction `subcritical_hopf_form`.

    Args:
        x:
            The initial real part of `z`.

        y:
            The initial imaginary part of `z`.

        alpha:
            The bifurcation parameter `alpha`, the linear growth rate.

        omega:
            The angular frequency `ω` at small amplitude.

        q:
            The nonlinear frequency shift `q` of the cubic term.

        gamma:
            The stabilizing quintic coefficient `gamma`, positive.

        s:
            The nonlinear frequency shift `s` of the quintic term.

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
        - Bertin 2021
    """

    _topics = ('bifurcation', 'normal form', 'ode', 'limit cycle', 'bistability', 'hysteresis')

    def __init__(
        self,
        *,
        x: float = 0.1,
        y: float = 0.0,
        alpha: float = -0.1,
        omega: float = 1.0,
        q: float = 0.0,
        gamma: float = 1.0,
        s: float = 0.0,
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
        self.alpha = alpha
        self.omega = omega
        self.q = q
        self.gamma = gamma
        self.s = s

    def _build_system(self) -> System:
        """Return the system of the normal form and its laws."""
        form = SubcriticalHopfFormInteraction(
            'subcritical_hopf_form',
            target='form',
            alpha=self.alpha,
            omega=self.omega,
            q=self.q,
            gamma=self.gamma,
            s=self.s,
        )
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x, 'y': self.y})],
            interactions=[form],
        )


SYSTEM = 'subcritical_hopf_form'
SWEEP = [(0.0, -0.1), (50.0, -0.35), (100.0, -0.1), (150.0, 0.3), (230.0, -0.1)]


def alpha_at(time):
    """Return the value of alpha that the sweep holds at a time."""
    return [value for start, value in SWEEP if start <= time][-1]


system = SubcriticalHopfFormSystem(x=1.0, alpha=-0.1)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
starts, values = (np.array(column) for column in zip(*SWEEP, strict=True))
drive = {'subcritical_hopf_form.alpha': (starts, values)}
trajectory = system.prepare().simulate(horizon=np.arange(291.0), data=drive, observers=[observer])

# %%
# Amplitude along the sweep and the two attractors
# ------------------------------------------------
# The amplitude `r = |z|` of the run should sit on the cycle radius `r² = (1 + √(1 + 4 alpha)) / 2` during the first and
# the last stays at `alpha = -0.1`, and near 0 during the middle one. Started from a small and from a large amplitude,
# runs at fixed `alpha` should end on different attractors exactly in the bistable window `-1/4 < alpha < 0`.

amplitude = np.hypot(trajectory.get_values('form.x'), trajectory.get_values('form.y'))
alphas = np.linspace(-0.4, 0.2, 25)
finals = {
    start: [
        np.hypot(
            *SubcriticalHopfFormSystem(x=start, alpha=alpha).prepare().simulate(horizon=np.arange(151.0)).states[-1],
        )
        for alpha in alphas
    ]
    for start in (0.05, 1.2)
}
branch = np.linspace(-0.25, 0.2, 200)
fig, (sweep, attractors) = plt.subplots(1, 2, figsize=(11, 4))
sweep.plot(trajectory.times, amplitude, label='amplitude $r$')
sweep.plot(trajectory.times, [alpha_at(time) for time in trajectory.times], label=r'$\alpha$')
sweep.axhline(np.sqrt((1 + np.sqrt(1 - 0.4)) / 2), color='black', linestyle=':', label=r'cycle at $\alpha = -0.1$')
sweep.set_xlabel('time')
sweep.set_ylabel('value')
sweep.set_title('Same alpha, different attractors')
sweep.legend(fontsize=8)
attractors.plot(branch, np.sqrt((1 + np.sqrt(1 + 4 * branch)) / 2), color='black', label='stable cycle')
attractors.plot(branch[branch < 0], np.sqrt((1 - np.sqrt(1 + 4 * branch[branch < 0])) / 2), '--', color='black')
attractors.plot([-0.4, 0.0], [0.0, 0.0], color='black')
attractors.plot(alphas, finals[0.05], 'o', fillstyle='none', label='from $r = 0.05$')
attractors.plot(alphas, finals[1.2], 'x', label='from $r = 1.2$')
attractors.axvspan(-0.25, 0.0, alpha=0.15, label='bistable window')
attractors.set_xlabel(r'$\alpha$')
attractors.set_ylabel('final amplitude')
attractors.set_title('Focus, stable and unstable (dashed) cycles')
attractors.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the subcritical Hopf form is bistable and shows
# hysteresis.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(SubcriticalHopfFormSystem(x=1.0, alpha=-0.1))

# Check that the focus and the cycle of radius `r² = (1 + √(1 + 4 alpha)) / 2` attract small and large starts.
alpha = -0.1
radius = math.sqrt((1 + math.sqrt(1 + 4 * alpha)) / 2)
small = SubcriticalHopfFormSystem(x=0.1, alpha=alpha).prepare().simulate(horizon=_horizon(100, 0.1)).states[-1]
large = SubcriticalHopfFormSystem(x=1.0, alpha=alpha).prepare().simulate(horizon=_horizon(100, 0.1)).states[-1]
assert np.hypot(*small) < 1e-3
np.testing.assert_allclose(np.hypot(*large), radius, rtol=0.0, atol=0.0001)
gone = SubcriticalHopfFormSystem(x=1.0, alpha=-0.3).prepare().simulate(horizon=_horizon(100, 0.1)).states[-1]
assert np.hypot(*gone) < 1e-3


# Check that the amplitude at alpha = -0.1 depends on whether alpha came from below the fold or from above 0.
def _alpha_steps(t):
    """Return -0.1 until time 50, 0.2 until 150, -0.1 until 250, and -0.3 afterwards."""
    changes = [(50, -0.1), (150, 0.2), (250, -0.1)]
    return next((value for end, value in changes if t < end - 0.05), -0.3)


system = SubcriticalHopfFormSystem(x=0.01, alpha=-0.1).prepare().system_
times = np.arange(3501) * 0.1
data = {'subcritical_hopf_form.alpha': (times, np.array([_alpha_steps(time) for time in times]))}
trajectory = system.prepare().simulate(times, data=data)
before, after, fallen = (np.hypot(*trajectory.states[np.argmin(np.abs(trajectory.times - t))]) for t in (50, 250, 350))
assert before < 1e-3
assert after > 0.9
assert fallen < 1e-3
