"""
# Bernoulli process

Each of six sequences adds a success with probability 1/2 at every step, so the success counts climb as noisy
staircases around the line `p t`, spreading apart as the square root of the number of trials.
"""

# %%
# Six sequences run for 100 trials with `p = 0.5`. The default blueprint shows the success count of every sequence,
# with their mean and standard deviation.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from scipy import stats

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class BernoulliTrialView(AgentViewProtocol, Protocol):
    """View of a sequence of Bernoulli trials, with its values as attributes."""

    outcome: float
    successes: float


class BernoulliTrialElement(Element):
    """Sequences of trials, each with the outcome `outcome` of its last trial and its number `successes` of successes.

    Args:
        label:
            The label of the sequences.

        outcome:
            The initial outcome, 1 for a success and 0 for a failure, one per sequence or shared.

        successes:
            The initial number of successes, one per sequence or shared.

        n_members:
            The number of sequences, or `None` for one.
    """

    _visual = ('histograms', {'color_by': 'successes'})

    def __init__(
        self,
        label: str,
        *,
        outcome: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        successes: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.outcome = outcome
        self.successes = successes


class BernoulliTrialInteraction(Interaction):
    """A Bernoulli trial at every step, a success with the probability `p`, counted in `successes`.

    Every sequence runs the rule once per step.

    Args:
        label:
            The label of the interaction.

        target:
            The sequences whose outcomes and numbers of successes the rule sets.

        p:
            The probability of a success.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(self, label: str, *, target: Role = 'trials', p: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.p = p

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the trial of every sequence as the rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._run_trial)]

    def _run_trial(self, agent: BernoulliTrialView, system: SystemView) -> None:
        """Run one trial of a sequence and count its success."""
        agent.outcome = float(system.random_state.random() < self.p)
        agent.successes += agent.outcome


class BernoulliProcessSystem(BaseSystem):
    """Independent Bernoulli processes, one success or failure per step.

    Their success counts are binomial.

    The trials are agents whose values `outcome` and `successes` are read with `TrajectoryResult.get_agents`, and the
    trajectory records their number `trials.count`.

    Args:
        n_sequences:
            The number of independent sequences of trials.

        p:
            The probability of a success.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
        - Thurner et al. 2018
    """

    _topics = ('counting process', 'agents', 'independent trials')

    def __init__(
        self,
        *,
        n_sequences: int = 20,
        p: float = 0.5,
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
        self.n_sequences = n_sequences
        self.p = p

    def _build_system(self) -> System:
        """Return the system of the sequences and their trials."""
        return System(
            self.label,
            elements=[BernoulliTrialElement('trials', n_members=self.n_sequences)],
            interactions=[BernoulliTrialInteraction('trial', target='trials', p=self.p)],
        )


SYSTEM = 'bernoulli_process'


def successes(trajectory):
    """Return the success counts, one row per step and one column per sequence."""
    return np.array(
        [trajectory.get_agents('trials', frame).values['successes'] for frame in range(len(trajectory.times))],
    )


observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = BernoulliProcessSystem(n_sequences=6, random_state=0).prepare().simulate(horizon=100, observers=[observer])

# %%
# Binomial counts
# ---------------
# Over 2000 sequences the number of successes after `n` trials should follow the binomial distribution `B(n, p)`,
# here with mean 50 and variance 25 at `n = 100`, for `p = 0.5` and for `p = 0.2`.

fig, ax = plt.subplots(figsize=(6.5, 4.5))
grid = np.arange(0, 80)
for p, color in ((0.2, 'C1'), (0.5, 'C0')):
    final = successes(
        BernoulliProcessSystem(n_sequences=2000, p=p, random_state=1).prepare().simulate(horizon=100),
    )
    ax.hist(final[-1], bins=np.arange(-0.5, 80.5), density=True, alpha=0.5, color=color, label=f'simulated, p = {p}')
    ax.plot(grid, stats.binom.pmf(grid, 100, p), '.-', color=color, markersize=3, label=f'B(100, {p})')
ax.set_xlabel('successes after 100 trials')
ax.set_ylabel('probability')
ax.set_title('Success counts are binomial')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the successes of Bernoulli sequences average `p n`.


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


check_system(BernoulliProcessSystem(n_sequences=6, random_state=0))

# Check that Bernoulli successes average `p n`.
successes = _run(BernoulliProcessSystem(n_sequences=100, p=0.3), 100).get_agents('trials', 100).values['successes']
np.testing.assert_allclose(successes.mean(), 30, rtol=0.05, atol=0.0)
