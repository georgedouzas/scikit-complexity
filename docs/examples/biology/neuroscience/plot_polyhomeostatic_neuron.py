"""
# Polyhomeostatic neuron

A neuron driven by a periodic input adapts its gain and its threshold until its firing rate follows not only a target
mean but a target distribution, the exponential one of maximal entropy. Its mean rate drifts to the target while gain
and threshold settle.
"""

# %%
# The example builds `PolyhomeostaticNeuronSystem` with the target mean rate `mu = 0.2`. The observer saves every second
# step with the default blueprint, whose primary view is the time series of the potential, the gain, and the threshold.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sin
from sage.sets.real_set import RealSet

from shared.biology.neuroscience import LeakyIntegrationInteraction
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    logistic,
)
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable


class PolyhomeostaticNeuronElement(Element):
    """Rate neuron that adapts its gain and threshold.

    The adaptation makes its firing rate exponentially distributed.

    The membrane potential `x` integrates the input `I0 + A sin(omega t)` with rate `Gamma`, and the neuron fires at
    rate `y = 1 / (1 + exp(a (b - x)))`. Stochastic gradient descent on the Kullback-Leibler divergence between the
    distribution of `y` and an exponential of mean `mu` gives `a' = eps_a (1/a + (x - b) d)` and `b' = -eps_b a d`
    with `d = 1 - (2 + 1/mu) y + y²/mu`. The element holds the states and constants and has no laws of its own: the
    relaxation and plasticity interactions of `PolyhomeostaticNeuronSystem` read its constants.

    Args:
        label:
            The label of the neuron.

        x:
            The initial membrane potential.

        a:
            The initial gain.

        b:
            The initial threshold.
    """

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.0,
        a: Annotated[float, RealSet.open(0, oo)] = 1.0,
        b: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.a = a
        self.b = b


class PolyhomeostaticNeuronSystem(BaseSystem):
    """A neuron that adapts its gain and threshold.

    The adaptation makes its firing rate approach an exponential distribution.

    Polyhomeostatic optimization targets the whole distribution of the firing rate, the one of maximal entropy for a
    given mean `mu`, rather than its mean alone. The neuron is driven by a periodic input, and the time average of its
    rate approaches `mu` as gain and threshold adapt. The system has the potential `neuron.x`, the gain `neuron.a`, and
    the threshold `neuron.b`.

    Args:
        mu:
            The target mean firing rate.

        eps_a:
            The adaptation rate of the gain.

        eps_b:
            The adaptation rate of the threshold.

        I0:
            The mean input.

        A:
            The amplitude of the periodic input.

        omega:
            The angular frequency of the periodic input.

        Gamma:
            The leak rate of the membrane potential.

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

    References:
        - Triesch 2005
        - Markovic and Gros 2010
        - Gros 2015
    """

    _topics = ('neuron', 'homeostasis', 'adaptation', 'information')

    def __init__(
        self,
        *,
        mu: float = 0.2,
        eps_a: float = 0.05,
        eps_b: float = 0.05,
        I0: float = 0.0,
        A: float = 1.0,
        omega: float = 1.0,
        Gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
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
        self.mu = mu
        self.eps_a = eps_a
        self.eps_b = eps_b
        self.I0 = I0
        self.A = A
        self.omega = omega
        self.Gamma = Gamma

    @staticmethod
    def _get_kl_gradient(neuron: SimpleNamespace, mu: Expression) -> Expression:
        """Return the factor `d = 1 - (2 + 1/mu) y + y²/mu` of the gradient.

        The gradient is the one of the polyhomeostatic neuron, with the target mean rate `mu` that the gain plasticity
        holds.
        """
        rate = logistic(neuron.x, neuron.b, 1 / neuron.a)
        gradient: Expression = 1 - (2 + 1 / mu) * rate + rate**2 / mu
        return gradient

    def _build_system(self) -> System:
        """Return the system of a neuron."""
        neuron = PolyhomeostaticNeuronElement('neuron')
        interactions = [
            LeakyIntegrationInteraction(
                'membrane',
                target='neuron',
                state='x',
                constants={'I0': self.I0, 'A': self.A, 'omega': self.omega, 'Gamma': self.Gamma},
                goal=lambda s: s.I0 + s.A * sin(s.omega * s.t),
                time=lambda s: 1 / s.Gamma,
            ),
            Interaction(
                'gain_plasticity',
                roles={'target': 'neuron'},
                constants={'eps_a': self.eps_a, 'mu': self.mu},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('neuron.a'),
                        rate=s.get_value('eps_a')
                        * (
                            1 / s.get_value('neuron.a')
                            + (s.get_value('neuron.x') - s.get_value('neuron.b'))
                            * self._get_kl_gradient(s.get_value('neuron'), s.get_value('mu'))
                        ),
                    ),
                ],
            ),
            Interaction(
                'threshold_plasticity',
                roles={'target': 'neuron'},
                constants={'eps_b': self.eps_b},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('neuron.b'),
                        rate=-s.get_value('eps_b')
                        * s.get_value('neuron.a')
                        * self._get_kl_gradient(s.get_value('neuron'), s.get_value('gain_plasticity').mu),
                    ),
                ],
            ),
        ]
        return System(self.label, components=[neuron, *interactions])


SYSTEM = 'polyhomeostatic_neuron'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = PolyhomeostaticNeuronSystem(mu=0.2).prepare().simulate(horizon=np.arange(401), observers=[observer])

# %%
# The firing rate approaches its target
# -------------------------------------
# The rate is the sigmoid `y = 1 / (1 + exp(-a (x - b)))` of the potential `x`. Its running mean over a period of the
# input should approach the target `mu`, and the histogram of the late rates should be skewed towards low rates, like
# the exponential target.

x, gain, threshold = (
    trajectory.get_values('neuron.x'),
    trajectory.get_values('neuron.a'),
    trajectory.get_values('neuron.b'),
)
rate = 1 / (1 + np.exp(-gain * (x - threshold)))
window = round(2 * np.pi)
running = np.convolve(rate, np.ones(window) / window, mode='same')
fig, (series, histogram) = plt.subplots(1, 2, figsize=(11, 4))
series.plot(trajectory.times, rate, linewidth=0.6, label='rate')
series.plot(trajectory.times, running, label='running mean')
series.axhline(0.2, color='black', linestyle='--', label='target mu')
series.set_xlabel('time')
series.set_ylabel('firing rate')
series.set_title(f'Mean rate of the last half {rate[len(rate) // 2 :].mean():.3f}')
series.legend()
histogram.hist(rate[len(rate) // 2 :], bins=20, density=True)
histogram.set_xlabel('firing rate')
histogram.set_ylabel('density')
histogram.set_title('Rates of the last half: mostly low')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and adaptation brings the mean firing rate to its target.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(PolyhomeostaticNeuronSystem(mu=0.2))

run = PolyhomeostaticNeuronSystem(mu=0.2).prepare().simulate(horizon=_frames(600, 0.5))
x, a, b = run.get_values('neuron.x'), run.get_values('neuron.a'), run.get_values('neuron.b')
rate = 1 / (1 + np.exp(a * (b - x)))
assert abs(rate[run.times > 400].mean() - 0.2) < 0.05
fixed = PolyhomeostaticNeuronSystem(eps_a=0.0, eps_b=0.0).prepare().simulate(horizon=_frames(100, 0.5))
fixed_rate = 1 / (1 + np.exp(-fixed.get_values('neuron.x')[fixed.times > 50]))
assert abs(fixed_rate.mean() - 0.5) < 0.02
