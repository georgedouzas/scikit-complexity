"""
# Goodwin oscillator

A product that represses the synthesis of its own mRNA through an enzyme oscillates when the repression is steep, with
a Hill coefficient of 12.
"""

# %%
# The example builds `GoodwinOscillatorSystem` with three stages, mRNA `x1`, enzyme `x2`, and product `x3`, and a Hill
# coefficient of 12. The observer saves every third frame of the 60 time units with the default blueprint, whose
# primary view is the time series of the three concentrations.

import itertools
import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.kinetics import RepressionInteraction, SpeciesElement
from shared.checks import check_system
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

MIN_GOODWIN_STAGES = 2


class GoodwinOscillatorSystem(BaseSystem):
    """The Goodwin oscillator, a chain of stages.

    The last stage represses the synthesis of the first.

    The first stage, an mRNA, is synthesized at `a / (1 + (x_N / K)^n)` and every later stage at `k` times the stage
    before it, and every stage decays at rate `b`: `dx_1/dt = a / (1 + (x_N / K)^n) - b x_1` and `dx_i/dt = k x_(i-1) -
    b x_i`. The book points to BioModels and prints no equations, so the system takes the standard form of Goodwin with
    the degradation of Griffith. With equal degradation rates the fixed point loses stability when the loop gain passes
    `sec(pi / N)^N`, 8 for three stages. When `a` is large the repressor saturates and the gain is close to `n`, so
    three stages oscillate for Hill coefficients above about 8 and settle for lower ones. The concentrations and the
    time are dimensionless. The system has the concentrations `x1.x` to `x<n_stages>.x`.

    Args:
        n_stages:
            The number of stages, at least 2.

        x:
            The initial concentrations of the stages, or `None` for 0.1, 0.2, and so on.

        a:
            The maximal synthesis rate of the first stage.

        b:
            The degradation rate of every stage.

        K:
            The concentration of the last stage at half repression.

        n:
            The Hill coefficient of the repression.

        k:
            The synthesis rate of every later stage per unit of the stage before it.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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

    Raises:
        ValidationError:
            There are fewer than two stages, or the initial concentrations do not match them.

    References:
        - Raman 2021
        - Goodwin 1965
        - Griffith 1968
    """

    _topics = ('oscillator', 'negative feedback', 'Hill function', 'gene regulation', 'ode')

    def __init__(
        self,
        *,
        n_stages: int = 3,
        x: Sequence[float] | None = None,
        a: float = 100.0,
        b: float = 1.0,
        K: float = 1.0,
        n: float = 12.0,
        k: float = 1.0,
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
        self.n_stages = n_stages
        self.x = x
        self.a = a
        self.b = b
        self.K = K
        self.n = n
        self.k = k

    def _check(self) -> None:
        """Raise an error for fewer than two stages, or initial concentrations that do not match them.

        Raises:
            ValidationError:
                There are fewer than two stages, or the initial concentrations do not match them.
        """
        super()._check()
        n_initial = self.n_stages if self.x is None else len(self.x)
        if self.n_stages < MIN_GOODWIN_STAGES or n_initial != self.n_stages:
            error_msg = (
                f'GoodwinOscillatorSystem {self.label!r}: the loop needs at least 2 stages and one initial value of x '
                f'per stage, not {self.n_stages} stages and {n_initial} values.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the Goodwin oscillator.

        One synthesis holds the rate `k` of every stage after the first, and one degradation the rate `b` of every
        stage.
        """
        initial = [0.1 * index for index in range(1, self.n_stages + 1)] if self.x is None else list(self.x)
        labels = [f'x{index}' for index in range(1, self.n_stages + 1)]
        stages = [SpeciesElement(label, x=float(value)) for label, value in zip(labels, initial, strict=True)]
        repression = RepressionInteraction(
            'repression',
            products={(labels[0], 'x'): 1},
            modifiers={(labels[-1], 'x'): 1},
            alpha=self.a,
            K=self.K,
            n=self.n,
        )
        synthesis = Interaction(
            'synthesis',
            roles={label: label for label in labels},
            constants={'k': self.k},
            laws=lambda s: [
                DynamicLaw(target=vars(s)[target].x, rate=s.k * vars(s)[source].x)
                for source, target in itertools.pairwise(labels)
            ],
        )
        degradation = Interaction(
            'degradation',
            roles={label: label for label in labels},
            constants={'b': self.b},
            laws=lambda s: [DynamicLaw(target=vars(s)[label].x, rate=-s.b * vars(s)[label].x) for label in labels],
        )
        return System(self.label, elements=stages, interactions=[repression, synthesis, degradation])


SYSTEM = 'goodwin_oscillator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=3)
trajectory = GoodwinOscillatorSystem(n=12.0).prepare().simulate(horizon=np.arange(601) * 0.1, observers=[observer])

# %%
# The threshold of the Hill coefficient
# -------------------------------------
# With three stages that decay at the same rate, the fixed point loses its stability when the loop gain exceeds
# `sec(pi / 3)^3 = 8`. With a strong maximal synthesis the gain is close to the Hill coefficient, so the late amplitude
# of the product should be zero below a Hill coefficient of about 8 and grow above it.

coefficients = np.arange(4.0, 15.0)
amplitudes = []
for n in coefficients:
    late = GoodwinOscillatorSystem(n=float(n)).prepare().simulate(horizon=np.arange(2001) * 0.1)
    product = late.get_values('x3.x')[late.times >= 150.0]
    amplitudes.append(product.max() - product.min())
fig, (series, threshold) = plt.subplots(1, 2, figsize=(10, 4))
for name in ('x1', 'x2', 'x3'):
    series.plot(trajectory.times, trajectory.get_values(f'{name}.x'), label=name)
series.set_xlabel('time')
series.set_ylabel('concentration')
series.set_title('Sustained oscillations for n = 12')
series.legend()
threshold.plot(coefficients, amplitudes, 'o-')
threshold.axvline(8.0, color='grey', linestyle=':', label='secant threshold 8')
threshold.set_xlabel('Hill coefficient n')
threshold.set_ylabel('late amplitude of x3')
threshold.set_title('Oscillations appear above n = 8')
threshold.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the oscillator switches on at a Hill coefficient of
# eight.

SYSTEMS_PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-11)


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


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a seeded system, with its tuned solver unless one is given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, 0).prepare().simulate(_horizon(until, dt))


check_system(GoodwinOscillatorSystem(n=12.0))

# Three stages settle on the fixed point for a Hill coefficient of 6 and oscillate for 12.
amplitudes = {}
for n in (6.0, 12.0):
    trajectory = _run_with_solver(
        GoodwinOscillatorSystem(n_stages=3, n=n),
        until=200.0,
        dt=0.1,
        solver=SYSTEMS_PRECISE,
    )
    late = trajectory.get_values('x3.x')[trajectory.times >= 150.0]
    amplitudes[n] = late.max() - late.min()
assert amplitudes[6.0] < 1e-4
assert amplitudes[12.0] > 0.5
