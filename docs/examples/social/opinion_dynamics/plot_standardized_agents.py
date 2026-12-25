"""
# Standardized agents

As the temperature rises and falls again, the share `q` of 100 complex agents that show the characteristic drops from
1 to near 0 and later jumps back, at a lower temperature, while the magnetization `m` of the standardized agents orders
only at the lowest temperatures: two discontinuous standardization transitions with hysteresis and a continuous
ordering.
"""

# %%
# The example builds `StandardizedAgentsSystem` with `H = 50` configurations without the characteristic, the couplings
# `K = 10` and `J = 1`, and every agent standardized at the start, with a random spin. A schedule holds the
# temperature at 0.4 for 600 units of time, raises it linearly to 2.4 over 900 units, lowers it back to 0.4 over the
# next 900, and holds it again for 600, through the intensity of choice, its inverse. The observer saves every
# twelfth frame with the default blueprint, whose primary view is the time series of `q` and `m`.

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, ZZ, oo
from sage.sets.real_set import RealSet
from scipy.optimize import brentq
from scipy.special import gammaln

from shared.checks import check_system, expect_error
from shared.general.agents import ChoiceInteraction
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import TrajectoryResult
from skcomplex.engine.solvers import AgentView, BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import AnyArray, Array, Observable, Role, check_random_state

MARKED = 2
PHASE = 'default'
STANDARDIZED_AGENTS_SOLVER = MesaSolver(
    phases={PHASE: {'laws': [PHASE], 'activation': 'visits', 'groups': ('agents',)}},
)


class ComplexAgentView(AgentViewProtocol, Protocol):
    """View of an agent of the standardization system.

    Its states and parameters are attributes.
    """

    configuration: float
    spin: float


class ComplexAgentElement(Element):
    """Agent with many internal configurations.

    Two of them show a characteristic with the spin `1` or `-1`. Configuration 0 has the spin `S = 1`, configuration 1
    the spin `S = -1`, and the configurations from 2 to `H + 1` the spin 0. In `StandardizedAgentsSystem`, an agent rule
    sets the spin after every change of configuration.

    Args:
        label:
            The label of the agent or group.

        configuration:
            The internal configuration, from 0 to `H + 1`.

        spin:
            The spin of the configuration.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        configuration: Annotated[object, NN] = 2.0,
        spin: Annotated[object, ZZ] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.configuration = configuration
        self.spin = spin


class StandardizationInteraction(ChoiceInteraction):
    """Changes of configuration of random agents.

    They are accepted with the logistic probability of their gain in utility. The utility of agent `i` is
    `u_i = K / N sum_j |S_i| |S_j| + J / N sum_j S_i S_j` over the other agents. An agent proposes a configuration drawn
    uniformly from the `H + 2` configurations, its own included, and takes it with the probability
    `1 / (1 + exp(-beta (u_i' - u_i)))` of the rule `'fermi'`, so the agents sample `P ~ exp(beta E)`. The utilities
    read the counts of the configurations of the group, so every proposal sees the changes accepted before it. In
    `StandardizedAgentsSystem`, a phase of visits draws `N` agents with replacement every unit of time.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents.

        K:
            The coupling of the characteristics `|S_i|`, which standardizes the agents.

        J:
            The coupling of the spins `S_i`, which orders the standardized agents.

        H:
            The number of configurations without the characteristic.

        intensity:
            The intensity of choice `beta`, the inverse of the temperature.

        activity:
            The probability that a visited agent proposes a configuration.

        phase:
            The phase of the step the choice runs in, or `''` for the default phase.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: Annotated[float, RealSet.closed_open(0, oo)] = 10.0,
        J: float = 1.0,
        H: int = 50,
        intensity: float = 2.0,
        activity: float = 1.0,
        phase: str = '',
    ) -> None:
        super().__init__(
            label,
            target=target,
            state='configuration',
            options=tuple(float(option) for option in range(H + MARKED)),
            utility=self._get_utility,
            rule='fermi',
            intensity=intensity,
            schedule='member',
            activity=activity,
            phase=phase,
            proposal='all',
        )
        self.K = K
        self.J = J
        self.H = H

    def _get_utility(self, agent: ComplexAgentView, system: SystemViewProtocol, option: float) -> float:
        """Return the utility of a configuration for an agent.

        It is read from the counts of the configurations of the others.
        """
        counts = system.get_composition('target', 'configuration')
        up, down = counts.get(0.0, 0), counts.get(1.0, 0)
        spin, new = float(StandardizationInteraction._get_spins(np.array(agent.configuration))), float(
            StandardizationInteraction._get_spins(np.array(option)),
        )
        standardizing = system.get_parameter('K') * abs(new) * (up + down - abs(spin))
        ordering = system.get_parameter('J') * new * (up - down - spin)
        return (standardizing + ordering) / sum(counts.values())

    @staticmethod
    def _get_spins(configurations: Array) -> Array:
        """Return the spin of each configuration.

        It is 1 for configuration 0, -1 for configuration 1, and 0 otherwise.
        """
        return np.select([configurations == 0, configurations == 1], [1.0, -1.0], 0.0)


def _get_standardization(spins: AnyArray) -> float:
    """Return the share `q` of agents that show the characteristic.

    It is the mean of `|S_i|`.
    """
    return float(np.mean(np.abs(spins)))


class StandardizedAgentsSystem(BaseSystem):
    """Complex agents whose interactions make them standardized.

    They all show one characteristic, and are ordered. Below the temperature `T_S = K / (2 ln(H / 2))` the most probable
    share of agents with the characteristic jumps from `q ~ 0` to `q ~ 1`, a discontinuous transition, and below
    `T_M = J` the standardized agents order, with a magnetization `m` of either sign. Both states are long-lived on
    either side of `T_S` in large groups, so the initial share `standardized` selects the branch that the run follows.
    The system has the group `agents`, the share `q` of agents with the characteristic, and the magnetization `m`, the
    mean spin.

    Args:
        n_agents:
            The number of agents `N`.

        K:
            The coupling of the characteristics `|S_i|`, which standardizes the agents.

        J:
            The coupling of the spins `S_i`, which orders the standardized agents.

        T:
            The temperature, the randomness of the choices.

        H:
            The number of configurations without the characteristic.

        standardized:
            The initial share of agents with the characteristic, each with a random spin. The others start in random
            configurations without it.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bertin 2021
        - Bertin and Jensen 2019
    """

    _topics = ('agents', 'standardization', 'phase transition', 'large deviations', 'mean field')
    _observables = (
        Observable('q', group='agents', variable='spin', kind=_get_standardization),
        Observable('m', group='agents', variable='spin', kind='mean'),
    )

    def __init__(
        self,
        *,
        n_agents: int = 100,
        K: float = 10.0,
        J: float = 1.0,
        T: float = 0.5,
        H: int = 50,
        standardized: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = STANDARDIZED_AGENTS_SOLVER,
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
        self.n_agents = n_agents
        self.K = K
        self.J = J
        self.T = T
        self.H = H
        self.standardized = standardized

    @staticmethod
    def _set_spin(agent: ComplexAgentView, system: SystemViewProtocol) -> None:
        """Set the spin of an agent to the spin of its configuration."""
        del system
        agent.spin = float(StandardizationInteraction._get_spins(np.array(agent.configuration)))

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        marked = rng.random(self.n_agents) < self.standardized
        configurations = np.where(
            marked,
            rng.integers(MARKED, size=self.n_agents),
            rng.integers(MARKED, self.H + MARKED, size=self.n_agents),
        )
        configurations = configurations.astype(float)
        return System(
            self.label,
            elements=[
                ComplexAgentElement(
                    'agents',
                    configuration=configurations,
                    spin=StandardizationInteraction._get_spins(configurations),
                    n_members=self.n_agents,
                ),
            ],
            interactions=[
                StandardizationInteraction(
                    'standardization',
                    target='agents',
                    K=self.K,
                    J=self.J,
                    H=self.H,
                    intensity=1 / self.T,
                    phase=PHASE,
                ),
                Interaction(
                    'spin',
                    roles={'target': 'agents'},
                    laws=lambda s: [DynamicLaw(target=s.target, update=self._set_spin, label=PHASE)],
                ),
            ],
        )


SYSTEM = 'standardized_agents'
K, J, H = 10.0, 1.0, 50
LOW, HIGH, HOLD, RAMP = 0.4, 2.4, 600.0, 900.0
PEAK, END = HOLD + RAMP, 2 * (HOLD + RAMP)


def temperature_at(time):
    """Return the temperature of the schedule at a time, held low, raised, lowered, and held low again."""
    return LOW + (HIGH - LOW) * float(np.clip(1 - abs(time - PEAK) / RAMP, 0, 1))


system = StandardizedAgentsSystem(n_agents=100, K=K, J=J, H=H, T=LOW, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=12)
frames = np.arange(END + 1)
intensity = (frames, np.array([1 / temperature_at(time) for time in frames]))
trajectory = system.prepare().simulate(horizon=END, data={'standardization.intensity': intensity}, observers=[observer])

# %%
# Order parameters against the temperature
# ----------------------------------------
# The joint distribution of `q` and `m` takes the large deviation form `P ~ exp(N f(q, m))` with
# `f = g + K q^2 / 2T + J m^2 / 2T + (1 - q) ln H + q ln 2` and the mixing entropy
# `g = -(1 - q) ln(1 - q) - (q - m) ln(q - m) / 2 - (q + m) ln(q + m) / 2`.
# Its global maximum jumps from `q ~ 0` to `q ~ 1` at `T_S = K / (2 ln(H / 2))`, and `m` orders below
# `T_M = J`. The run should follow the branch it is on past `T_S` on both ramps, since the jump needs a fluctuation of
# the whole group, and should leave it at the spinodals, where the branch stops being a local maximum. On the
# standardized branch, `|m|` should approach the maximum of `f` at the low temperature and lag behind it on both
# ramps, since an agent changes the sign of its spin only when it proposes the opposite marked configuration, once in
# `H + 2` proposals.


def rate_function(q, m, temperature):
    """Return the rate function f(q, m) of the standardized agents at a temperature."""
    with np.errstate(divide='ignore', invalid='ignore'):
        entropy = -np.nan_to_num((1 - q) * np.log(1 - q)) - np.nan_to_num((q - m) * np.log(q - m)) / 2
        entropy -= np.nan_to_num((q + m) * np.log(q + m)) / 2
    return entropy + (K * q**2 + J * m**2) / (2 * temperature) + (1 - q) * np.log(H) + q * np.log(2)


q_grid, m_grid = np.meshgrid(np.linspace(0, 1, 401), np.linspace(0, 1, 401), indexing='ij')
inside = m_grid <= q_grid
temperatures = np.linspace(LOW, HIGH, 60)
peaks = []
for temperature in temperatures:
    values = np.where(inside, rate_function(q_grid, m_grid, temperature), -np.inf)
    best = np.unravel_index(np.argmax(values), values.shape)
    peaks.append((q_grid[best], m_grid[best]))
maxima = np.array(peaks)
times = trajectory.times
ramp = np.array([temperature_at(time) for time in times])
rising = times <= PEAK

fig, (share, order) = plt.subplots(1, 2, figsize=(10, 4))
for axis, name in ((share, 'q'), (order, 'm')):
    values = np.abs(trajectory.get_values(name))
    axis.plot(ramp[rising], values[rising], '.', markersize=3, label='temperature rising')
    axis.plot(ramp[~rising], values[~rising], '.', markersize=3, label='temperature falling')
    axis.plot(temperatures, maxima[:, 0 if name == 'q' else 1], color='black', label='maximum of f')
    axis.set_xlabel('temperature T')
    axis.legend()
share.axvline(K / (2 * np.log(H / 2)), color='grey', linestyle='--')
share.set_ylabel('share q of standardized agents')
share.set_title('Standardization with hysteresis around T_S')
order.axvline(J, color='grey', linestyle='--')
order.set_ylabel('magnetization |m|')
order.set_title('Ordering below T_M = J')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the shares match the exact distribution and the
# magnetization its mean field value, and the general choices reach their Boltzmann distributions.


check_system(StandardizedAgentsSystem(n_agents=100, K=K, J=J, H=H, T=LOW, random_state=0))

# The time-averaged share q of ten agents matches the exact distribution P ~ exp(E / T).
size, configurations, K = 10, 20, 4.0
temperature = K / (2 * np.log(configurations / 2))
marked = np.arange(size + 1)
weights = gammaln(size + 1) - gammaln(marked + 1) - gammaln(size - marked + 1)
weights += marked * np.log(2) + (size - marked) * np.log(configurations)
weights += K * marked * (marked - 1) / (2 * size * temperature)
probabilities = np.exp(weights - weights.max()) / np.exp(weights - weights.max()).sum()
system = StandardizedAgentsSystem(
    n_agents=size,
    K=K,
    J=0.0,
    T=temperature,
    H=configurations,
    standardized=0.0,
    random_state=0,
).prepare()
q = system.simulate(horizon=5000).get_values('q')
assert abs(q[200:].mean() - (np.sum(probabilities * marked / size))) <= 0.04

# Standardized agents magnetize below T_M = J, to the root of m = tanh(J m / T), and not above.
for temperature, ordered in [(0.5, True), (1.3, False)]:
    system = StandardizedAgentsSystem(n_agents=100, K=10.0, J=1.0, T=temperature, H=50, random_state=0).prepare()
    trajectory = system.simulate(horizon=600)
    magnetization = np.abs(trajectory.get_values('m')[-200:]).mean()
    assert trajectory.get_values('q')[-200:].mean() > 0.95
    if ordered:
        assert abs(magnetization - (brentq(lambda m, t=temperature: m - np.tanh(m / t), 0.1, 1.0))) <= 0.08
    else:
        assert magnetization < 0.2

# The general choice interaction that the standardization extends reaches the distributions of its rules.

GLAUBER_ROOT = 0.9575040240772687


class ChooserView(AgentView):
    """View of a chooser, with its option."""

    option: float


class ChooserElement(Element):
    """Members with one discrete state."""

    def __init__(
        self,
        label: str,
        *,
        option: Annotated[object, ZZ] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.option = option

    @classmethod
    def _get_view(cls) -> type[ChooserView]:
        """Return the view of a chooser, which types its option."""
        return ChooserView


class PayoffFeedback(Interaction):
    """Reporter of a constant payoff of option 1 after every choice."""

    _law_classes = (UpdateLaw,)
    _reports: ClassVar[tuple[str, ...]] = ('payoff',)

    def __init__(self, label: str, *, phase: str = '') -> None:
        super().__init__(label)
        self.phase = phase

    def _prepare(self, context=None):
        """Set the rule that reports the payoff in its phase."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context, update=self._act, label=self.phase)]

    def _act(self, system: SystemView) -> None:
        """Report the payoff of option 1."""
        system.report('payoff', 5.0)


def _run_choice(choice: ChoiceInteraction, initial: np.ndarray, until: int, seed: int = 0) -> TrajectoryResult:
    """Return the trajectory of a group of choosers bound to a choice."""
    group = ChooserElement('members', option=initial, n_members=len(initial))
    return System(elements=[group], interactions=[choice], random_state=seed).prepare().simulate(until)


def _fixed(namespace: object, option: float) -> float:
    """Return a utility equal to the option."""
    return option


def _fixed_agent(agent: object, system: object, option: float) -> float:
    """Return a utility equal to the option, for agents."""
    return option


def _agent_field(agent: ChooserView, system: SystemView, option: float) -> float:
    """Return the option times the mean option of the group in the last step, read once per step."""
    cached = system.storage.get('mean')
    if not isinstance(cached, tuple) or cached[0] != system.time:
        cached = (system.time, float(np.mean([member.option for member in system.get_agents('target', ChooserView)])))
        system.storage['mean'] = cached
    return option * cached[1]


def _last_payoff(agent: object, system: SystemView, option: float) -> float:
    """Return the last payoff of option 1 that the feedback reported, zero for option 0 and before any report."""
    history = system.get_history('feedback.payoff', 1)
    return option * float(history[-1]) if len(history) else 0.0


def _frequencies(values: np.ndarray, count: int) -> np.ndarray:
    """Return the frequency of every option among integer values."""
    return np.bincount(values.astype(int).ravel(), minlength=count) / values.size


def test_choice_interaction_logit_reaches_mean_field() -> None:
    """Test that fully connected spins under the logit rule at intensity 2 reach the root of `m = tanh(2 m)`."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(-1, 1),
        utility=lambda s, option: option * reduction(s.target.option, kind='mean'),
        rule='logit',
        intensity=2.0,
    )
    initial = np.where(np.random.default_rng(0).random(1000) < 0.7, 1.0, -1.0)
    magnetization = _run_choice(choice, initial, 40).get_values('members.option').mean(axis=1)
    assert abs(magnetization[-10:].mean() - GLAUBER_ROOT) < 0.02
    assert abs(np.tanh(2 * GLAUBER_ROOT) - GLAUBER_ROOT) < 1e-12


def test_choice_interaction_agent_logit_reaches_mean_field() -> None:
    """Test that fully connected agents under the logit rule at intensity 2 reach the root of `m = tanh(2 m)`."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(-1, 1),
        utility=_agent_field,
        intensity=2.0,
        schedule='synchronous',
    )
    initial = np.where(np.random.default_rng(0).random(400) < 0.7, 1.0, -1.0)
    trajectory = _run_choice(choice, initial, 30)
    magnetization = [trajectory.get_agents('members', frame).values['option'].mean() for frame in range(20, 31)]
    assert abs(np.mean(magnetization) - GLAUBER_ROOT) < 0.03


def test_choice_interaction_logit_draws_softmax_probabilities() -> None:
    """Test that the logit rule draws every option with probability `exp(beta u) / sum`."""
    choice = ChoiceInteraction('choice', target='members', state='option', options=(0, 1, 2), utility=_fixed)
    values = _run_choice(choice, np.zeros(20000), 10).get_values('members.option')[1:]
    expected = np.exp([0.0, 1.0, 2.0]) / np.exp([0.0, 1.0, 2.0]).sum()
    assert np.allclose(_frequencies(values, 3), expected, atol=0.01)


def test_choice_interaction_proposal_rules_reach_boltzmann_distribution() -> None:
    """Test that the Metropolis and Fermi rules converge to the distribution `exp(beta u) / sum`."""
    for rule in ['metropolis', 'fermi']:
        choice = ChoiceInteraction(
            'choice',
            target='members',
            state='option',
            options=(0, 1, 2),
            utility=_fixed,
            rule=rule,
            intensity=0.5,
        )
        values = _run_choice(choice, np.zeros(5000), 60).get_values('members.option')[-20:]
        expected = np.exp([0.0, 0.5, 1.0]) / np.exp([0.0, 0.5, 1.0]).sum()
        assert np.allclose(_frequencies(values, 3), expected, atol=0.01)


def test_choice_interaction_agent_proposal_rules_reach_boltzmann_distribution() -> None:
    """Test that agents under the Metropolis and Fermi rules reach the distribution `exp(beta u) / sum`."""
    for rule in ['metropolis', 'fermi']:
        choice = ChoiceInteraction(
            'choice',
            target='members',
            state='option',
            options=(0, 1, 2),
            utility=_fixed_agent,
            rule=rule,
            intensity=0.5,
            schedule='synchronous',
        )
        trajectory = _run_choice(choice, np.zeros(2000), 40)
        values = np.concatenate([trajectory.get_agents('members', frame).values['option'] for frame in range(30, 41)])
        expected = np.exp([0.0, 0.5, 1.0]) / np.exp([0.0, 0.5, 1.0]).sum()
        assert np.allclose(_frequencies(values, 3), expected, atol=0.015)


def test_choice_interaction_heat_bath_proposals_reach_boltzmann_distribution() -> None:
    """Test that Fermi acceptance of proposals of every option reaches the distribution `exp(beta u) / sum`."""
    for schedule in [None, 'synchronous']:
        choice = ChoiceInteraction(
            'choice',
            target='members',
            state='option',
            options=(0, 1, 2),
            utility=_fixed if schedule is None else _fixed_agent,
            rule='fermi',
            intensity=0.5,
            schedule=schedule,
            proposal='all',
        )
        trajectory = _run_choice(choice, np.zeros(2000), 60)
        if schedule is None:
            values = trajectory.get_values('members.option')[-20:]
        else:
            values = np.concatenate(
                [trajectory.get_agents('members', frame).values['option'] for frame in range(40, 61)],
            )
        expected = np.exp([0.0, 0.5, 1.0]) / np.exp([0.0, 0.5, 1.0]).sum()
        assert np.allclose(_frequencies(values, 3), expected, atol=0.015)


def test_choice_interaction_heat_bath_proposals_keep_the_option_at_equal_utilities() -> None:
    """Test that proposals of every option keep the current one in a third of the draws of three equal options."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1, 2),
        utility=_fixed_agent,
        rule='metropolis',
        intensity=0.0,
        schedule='synchronous',
        proposal='all',
    )
    values = _run_choice(choice, np.zeros(3000), 1).get_agents('members', 1).values['option']
    assert np.allclose(np.mean(values == 0), 1 / 3, rtol=0, atol=0.03)


def test_choice_interaction_best_draws_among_the_largest_utilities() -> None:
    """Test that the best rule draws uniformly among the options of largest utility and never the others."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1, 2),
        utility=lambda s, option: min(option, 1),
        rule='best',
    )
    values = _run_choice(choice, np.zeros(10000), 3).get_values('members.option')[1:]
    assert np.allclose(_frequencies(values, 3), [0.0, 0.5, 0.5], atol=0.01)


def test_choice_interaction_agent_best_takes_the_largest_utility() -> None:
    """Test that agents under the best rule all take the option of largest utility."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1, 2),
        utility=_fixed_agent,
        rule='best',
        schedule='synchronous',
    )
    assert _run_choice(choice, np.zeros(50), 1).get_agents('members', 1).values['option'].tolist() == [2.0] * 50


def test_choice_interaction_activity_revises_a_share_of_members() -> None:
    """Test that with activity `p` a share `p` of the members revise in a step."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1),
        utility=_fixed,
        rule='best',
        activity=0.3,
    )
    values = _run_choice(choice, np.zeros(20000), 1).get_values('members.option')[1]
    assert abs(values.mean() - 0.3) < 0.015


def test_choice_interaction_agent_activity_revises_a_share_of_agents() -> None:
    """Test that with activity `p` a share `p` of the agents revise in a step."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1),
        utility=_fixed_agent,
        rule='best',
        activity=0.3,
        schedule='synchronous',
    )
    values = _run_choice(choice, np.zeros(5000), 1).get_agents('members', 1).values['option']
    assert abs(values.mean() - 0.3) < 0.03


def test_choice_interaction_random_sequential_sees_earlier_choices() -> None:
    """Test that under the random-sequential schedule every agent sees the choices made before it in the step."""

    def attend(agent: ChooserView, system: SystemView, option: float) -> float:
        """Return a utility of option 1 that is larger than that of option 0 while fewer than two agents hold it."""
        ones = sum(member.option for member in system.get_agents('target', ChooserView))
        return float(ones < 2) if option == 1 else 0.5

    sequential = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1),
        utility=attend,
        rule='best',
        schedule='random-sequential',
    )
    synchronous = ChoiceInteraction(**{**sequential.get_params(), 'schedule': 'synchronous'})
    finals = [
        _run_choice(sequential, np.zeros(4), 1, seed).get_agents('members', 1).values['option'] for seed in range(5)
    ]
    assert all(final.sum() == 2.0 for final in finals)
    assert _run_choice(synchronous, np.zeros(4), 1).get_agents('members', 1).values['option'].tolist() == [1.0] * 4


def test_choice_interaction_agent_utility_reads_the_history_of_the_system() -> None:
    """Test that an agent choice whose utility reads the payoffs reported in earlier steps takes the better option."""
    group = ChooserElement('members', n_members=30)
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1),
        utility=_last_payoff,
        intensity=4.0,
        schedule='synchronous',
        phase='choice',
    )
    system = System(
        elements=[group],
        interactions=[choice, PayoffFeedback('feedback', phase='report')],
        solver=MesaSolver(phases={'choice': {'laws': ['choice']}, 'report': {'laws': ['report']}}),
        random_state=0,
    )
    trajectory = system.prepare().simulate(5)
    assert 0.0 < trajectory.get_agents('members', 1).values['option'].mean() < 1.0
    assert trajectory.get_agents('members', 5).values['option'].mean() > 0.9


def test_choice_interaction_keeps_values_among_options() -> None:
    """Test that a proposal rule only ever sets the state to one of the options."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(-1, 1),
        utility=_fixed,
        rule='metropolis',
    )
    values = _run_choice(choice, np.ones(200), 10).get_values('members.option')
    assert set(np.unique(values).tolist()) <= {-1.0, 1.0}


def test_check_rejects_invalid_arguments_of_choice() -> None:
    """Test that an unknown variant, a single option, or a utility that is not callable is rejected."""
    for arguments, message in [
        ({'rule': 'glauber'}, 'Unknown rule'),
        ({'schedule': 'ordered'}, 'Unknown schedule'),
        ({'options': (1,)}, 'at least 2 options'),
        ({'utility': 1.0}, 'must be callable'),
        ({'proposal': 'current'}, 'Unknown proposal'),
        ({'ties': 'nearest'}, 'Unknown ties'),
    ]:
        values = {'target': 'members', 'state': 'option', 'options': (0, 1), 'utility': _fixed, **arguments}
        with expect_error(ValidationError, message):
            ChoiceInteraction('choice', **values).prepare()


def _flat(namespace: object, option: float) -> float:
    """Return the same utility for every option."""
    return 0.0


def _flat_agent(agent: object, system: object, option: float) -> float:
    """Return the same utility for every option, for agents."""
    return 0.0


def test_choice_best_rule_takes_the_first_of_tied_options_by_the_first_ties() -> None:
    """Test that the best rule with the ties `'first'` takes the first of the options of equal utility either way."""
    symbolic = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(2, 0, 1),
        utility=_flat,
        rule='best',
        ties='first',
    )
    agent = ChoiceInteraction(**{**symbolic.get_params(), 'utility': _flat_agent, 'schedule': 'synchronous'})
    assert set(_run_choice(symbolic, np.zeros(200), 1).get_values('members.option')[1].tolist()) == {2.0}
    assert set(_run_choice(agent, np.zeros(200), 1).get_agents('members', 1).values['option'].tolist()) == {2.0}


def test_choice_best_rule_draws_tied_options_uniformly_by_the_random_ties() -> None:
    """Test that the best rule with the ties `'random'` draws every option of equal utility equally often."""
    for schedule in [None, 'synchronous']:
        choice = ChoiceInteraction(
            'choice',
            target='members',
            state='option',
            options=(0, 1, 2),
            utility=_flat if schedule is None else _flat_agent,
            rule='best',
            schedule=schedule,
        )
        trajectory = _run_choice(choice, np.zeros(6000), 1)
        values = trajectory.get_values('members.option')[1] if schedule is None else trajectory.get_agents('members', 1)
        options = values if schedule is None else values.values['option']
        np.testing.assert_allclose(_frequencies(np.asarray(options), 3), [1 / 3] * 3, atol=0.03)


def test_choice_sequential_schedule_reads_the_choices_of_the_members_before() -> None:
    """Test that under the sequential schedule each member reads the choices of the members before it, in order."""

    def scarce(agent: ChooserView, system: SystemView, option: float) -> float:
        """Return a utility of option 1 that is positive while no agent holds it."""
        ones = sum(member.option for member in system.get_agents('target', ChooserView))
        return option * (0.5 - ones)

    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1),
        utility=scarce,
        rule='best',
        schedule='sequential',
    )
    assert _run_choice(choice, np.zeros(3), 1).get_agents('members', 1).values['option'].tolist() == [1.0, 0.0, 0.0]


def _near_goal(agent: object, system: SystemView, option: float) -> float:
    """Return a utility that falls with the distance of the option from the goal of the choice."""
    return -abs(option - system.get_parameter('goal'))


def test_choice_interaction_utility_reads_the_parameters_of_the_interaction() -> None:
    """Test that agents under the best rule take the goal the choice holds, after `set_params` too."""
    choice = ChoiceInteraction(
        'choice',
        target='members',
        state='option',
        options=(0, 1, 2),
        utility=_near_goal,
        rule='best',
        schedule='synchronous',
        params={'goal': 1.0},
    )
    assert _run_choice(choice, np.zeros(5), 1).get_agents('members', 1).values['option'].tolist() == [1.0] * 5
    choice.set_params(goal=2.0)
    assert _run_choice(choice, np.zeros(5), 1).get_agents('members', 1).values['option'].tolist() == [2.0] * 5


test_choice_interaction_logit_reaches_mean_field()
test_choice_interaction_agent_logit_reaches_mean_field()
test_choice_interaction_logit_draws_softmax_probabilities()
test_choice_interaction_proposal_rules_reach_boltzmann_distribution()
test_choice_interaction_agent_proposal_rules_reach_boltzmann_distribution()
test_choice_interaction_heat_bath_proposals_reach_boltzmann_distribution()
test_choice_interaction_heat_bath_proposals_keep_the_option_at_equal_utilities()
test_choice_interaction_best_draws_among_the_largest_utilities()
test_choice_interaction_agent_best_takes_the_largest_utility()
test_choice_interaction_activity_revises_a_share_of_members()
test_choice_interaction_agent_activity_revises_a_share_of_agents()
test_choice_interaction_random_sequential_sees_earlier_choices()
test_choice_interaction_agent_utility_reads_the_history_of_the_system()
test_choice_interaction_keeps_values_among_options()
test_check_rejects_invalid_arguments_of_choice()
test_choice_best_rule_takes_the_first_of_tied_options_by_the_first_ties()
test_choice_best_rule_draws_tied_options_uniformly_by_the_random_ties()
test_choice_sequential_schedule_reads_the_choices_of_the_members_before()
test_choice_interaction_utility_reads_the_parameters_of_the_interaction()
