"""
# Cusp normal form

As the asymmetry `beta1` is swept slowly up and back down inside the cusp, the state `x` follows one branch of
equilibria until the branch folds away, then jumps to the other branch, and on the way back it jumps at the opposite
fold: a hysteresis loop, the catastrophe of the cusp.
"""

# %%
# With `beta2 = 1` the system is bistable for `|beta1| < 2 / (3√3) ≈ 0.385`. The schedule moves `beta1` linearly from
# -0.6 to 0.6 and back over 600 time units, slowly compared with the relaxation time of order 1. The default blueprint
# with the parameters shows `x` and `beta1` as time series.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class CuspFormInteraction(Interaction):
    """The laws of the cusp normal form `x' = β1 + β2 x - x³`.

    Args:
        label:
            The label of the interaction.

        target:
            The element whose state `x` the flow moves.

        beta1:
            The asymmetry.

        beta2:
            The splitting parameter.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'form',
        beta1: float = 0.0,
        beta2: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta1 = beta1
        self.beta2 = beta2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of every state as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        beta1, beta2 = context.beta1, context.beta2
        self.laws_: list[BaseLaw] = [
            RateLaw(x, beta1 + beta2 * x - x**3),
        ]


class CuspFormSystem(BaseSystem):
    """The cusp normal form `x' = β1 + β2 x - x³`.

    The form is bistable inside the cusp `27 β1² < 4 β2³`.

    The system has the state `form.x`.

    Args:
        x:
            The initial value.

        beta1:
            The asymmetry.

        beta2:
            The splitting parameter.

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
        - Gros 2015
        - Dilão 2023
    """

    _topics = ('bifurcation', 'normal form', 'ode', 'bistability', 'hysteresis')

    def __init__(
        self,
        *,
        x: float = 0.5,
        beta1: float = 0.0,
        beta2: float = 1.0,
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
        self.beta1 = beta1
        self.beta2 = beta2

    def _build_system(self) -> System:
        """Return the system of the flow and its laws."""
        return System(
            self.label,
            elements=[Element('form', values={'x': self.x})],
            interactions=[CuspFormInteraction('cusp_form', target='form', beta1=self.beta1, beta2=self.beta2)],
        )


SYSTEM = 'cusp_form'
PERIOD = 600.0


def beta1_at(time):
    """Return the asymmetry along a triangular sweep from -0.6 to 0.6 and back."""
    phase = (time % PERIOD) / PERIOD
    return -0.6 + 2.4 * phase if phase < 0.5 else 1.8 - 2.4 * phase


system = CuspFormSystem(x=-1.0, beta1=-0.6, beta2=1.0)
observer = RerunObserver(
    SYSTEM,
    save_path=f'{SYSTEM}.rrd',
    blueprint='default',
    parameters=True,
    interval=3,
)
frames = np.arange(PERIOD + 1)
sweep = {'cusp_form.beta1': (frames, np.array([beta1_at(time) for time in frames]))}
trajectory = system.prepare().simulate(horizon=frames, data=sweep, observers=[observer])

# %%
# Hysteresis loop
# ---------------
# Plotted against `beta1`, the run should trace the outer stable branches of the equilibria `beta1 + x - x³ = 0`, jump
# up near the fold at `beta1 = +0.385` and down near `beta1 = -0.385`, a little past the folds, a delay of slow passage
# that shrinks with the sweep rate, and never visit the unstable middle branch.

fine_frames = np.arange(round(PERIOD / 0.1) + 1) * 0.1
fine_sweep = {'cusp_form.beta1': (fine_frames, np.array([beta1_at(time) for time in fine_frames]))}
fine = CuspFormSystem(x=-1.0, beta1=-0.6, beta2=1.0).prepare().simulate(horizon=fine_frames, data=fine_sweep)
x = np.linspace(-1.3, 1.3, 400)
branch = x**3 - x
fig, (loop, series) = plt.subplots(1, 2, figsize=(11, 4))
loop.plot(branch[np.abs(x) >= 1 / np.sqrt(3)], x[np.abs(x) >= 1 / np.sqrt(3)], '.', color='black', markersize=1)
loop.plot(branch[np.abs(x) < 1 / np.sqrt(3)], x[np.abs(x) < 1 / np.sqrt(3)], '--', color='gray', label='unstable')
loop.plot([beta1_at(time) for time in fine.times], fine.get_values('form.x'), color='C3', label='sweep')
loop.axvline(2 / (3 * np.sqrt(3)), color='C0', linestyle=':', label='folds')
loop.axvline(-2 / (3 * np.sqrt(3)), color='C0', linestyle=':')
loop.set_xlim(-0.65, 0.65)
loop.set_xlabel(r'$\beta_1$')
loop.set_ylabel('x')
loop.set_title('Hysteresis between the two folds')
loop.legend(fontsize=8)
series.plot(trajectory.times, trajectory.get_values('form.x'), label='x')
series.plot(trajectory.times, [beta1_at(time) for time in trajectory.times], label=r'$\beta_1$')
series.set_xlabel('time')
series.set_ylabel('value')
series.set_title('Jumps between the branches')
series.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the cusp form settles on the branch of its start.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=1, random_state=0, observables=()):
    """Return the trajectory of a system run with a frame duration and a random state, with its tuned solver."""
    return (
        _configured(system, random_state=random_state, observables=observables).prepare().simulate(_horizon(until, dt))
    )


check_system(CuspFormSystem(x=-1.0, beta1=-0.6, beta2=1.0))

# Check the bistability of the cusp form, which settles on the branch of its start.
np.testing.assert_allclose(_run(CuspFormSystem(x=0.5), 30, dt=0.5).get_values('form.x')[-1], 1.0, rtol=0.0, atol=0.0001)
np.testing.assert_allclose(
    _run(CuspFormSystem(x=-0.5), 30, dt=0.5).get_values('form.x')[-1],
    -1.0,
    rtol=0.0,
    atol=0.0001,
)
