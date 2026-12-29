"""
# Evolutionary Sherrington-Kirkpatrick game

256 agents learn to play ±1 on a Sherrington-Kirkpatrick landscape, each with a softmax policy at its own temperature,
and the least fit agent is replaced by a newcomer with a temperature drawn uniformly on [0, 2]. The temperatures start
uniform and evolve, by selection alone, to a narrow band of low temperatures at the edge between ergodic and frozen
learning. The view shows the histogram of the temperatures of the agents, which piles up at low temperatures.
"""

# %%
# The example builds `EvolutionarySKGameSystem` with memory 0.75, the value of Lesmana et al. Every third step
# replaces the least fit agent, and two steps of learning alone follow. The observer saves every 50th step with the
# default blueprint, whose primary view is the histogram of the temperatures. Every third frame of the
# trajectory holds the fitnesses that decide a replacement.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo, tanh
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.analysis import distribution, ergodicity, events, fit_law
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import both, draw, mod, reduction, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state


class LearnerElement(Element):
    """Agents of the evolutionary Sherrington-Kirkpatrick game.

    Every agent keeps an incentive `Q`, the value of action +1, an action `s = ±1`, a temperature `T`, a fitness `s Q`,
    and the reward `s h` of its last action.

    Args:
        label:
            The label of the agent or the group.

        incentive:
            The initial incentive `Q`, or one per agent.

        spin:
            The initial action, -1 or 1, or one per agent.

        temperature:
            The initial temperature `T` of the softmax policy, or one per agent.

        fitness:
            The initial fitness `s Q`, or one per agent.

        reward:
            The initial reward `s h`, or one per agent.

        n_members:
            The number of agents, or `None` for one.
    """

    _visual = ('histograms', {'color_by': 'temperature', 'histogram_first': True})

    def __init__(
        self,
        label: str,
        *,
        incentive: object = 0.0,
        spin: object = 1.0,
        temperature: object = 1.0,
        fitness: object = 0.0,
        reward: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.incentive = incentive
        self.spin = spin
        self.temperature = temperature
        self.fitness = fitness
        self.reward = reward


class SKLearningInteraction(Interaction):
    """Learning of the agents of the Sherrington-Kirkpatrick game, with the replacement of the least fit.

    Every step the incentive of an agent becomes `(1 - alpha) Q + alpha h` for the local field `h = Σ_j J_ij s_j`, the
    agent plays the action `s = ±1` by the softmax policy at its temperature `T`, and its fitness is `s Q`. When the
    agents evolve, the least fit one is replaced by a newcomer with no incentive and a temperature drawn uniformly up to
    `max_temperature`, who learns from the field at once. The reward `s h` of the last actions is kept.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the agents.

        memory:
            The weight `alpha` of the latest field in the incentive, so small values keep a long memory.

        max_temperature:
            The largest temperature of a newcomer.

        couplings:
            The coupling matrix `J`, one row and one column per agent.

        evolving:
            Whether the least fit agent is replaced.

        settling:
            The number of steps of learning alone after every replacement, so replacements happen when `t` is a
            multiple of `settling + 1`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        memory: Annotated[float, RealSet.closed_open(0, oo)] = 0.75,
        max_temperature: Annotated[float, RealSet.open(0, oo)] = 2.0,
        couplings: npt.ArrayLike | None = None,
        evolving: bool = True,
        settling: int = 2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.memory = memory
        self.max_temperature = max_temperature
        self.couplings = couplings
        self.evolving = evolving
        self.settling = settling

    @staticmethod
    def _get_softmax_action(incentive: Expression, temperature: Expression) -> Expression:
        """Return the action ±1 drawn from the softmax policy.

        The probability of the action is `exp(±Q / T) / (exp(Q / T) + exp(-Q / T))`.
        """
        return where(draw('action', 'uniform') < (1 + tanh(incentive / temperature)) / 2, 1, -1)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the replacement of the least fit agent, the learning, and the action.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, agents = context, context.get_value(self.target)
        field = reduction(agents.spin, weights=self.couplings)
        incentive, temperature = agents.incentive, agents.temperature
        if self.evolving:
            least = both(
                agents.fitness <= reduction(agents.fitness, kind='min'),
                mod(s.get_value('time'), self.settling + 1) < 1 / 2,
            )
            incentive = where(least, 0, agents.incentive)
            temperature = where(
                least,
                draw('newcomer', 'uniform', scale=s.get_value('max_temperature')),
                agents.temperature,
            )
        learned = (1 - s.get_value('memory')) * incentive + s.get_value('memory') * field
        action = self._get_softmax_action(learned, temperature)
        self.laws_ = [
            DynamicLaw(target=agents.incentive, update=learned),
            DynamicLaw(target=agents.temperature, update=temperature),
            DynamicLaw(target=agents.spin, update=action),
            DynamicLaw(target=agents.fitness, update=action * learned),
            DynamicLaw(target=agents.reward, update=agents.spin * field),
        ]


class EvolutionarySKGameSystem(BaseSystem):
    """The evolutionary Sherrington-Kirkpatrick game.

    The game self-organises to the edge of ergodicity breaking.

    After Lesmana et al. (2026, arXiv 2604.15669), `N` agents play ±1 on a Sherrington-Kirkpatrick landscape with
    symmetric Gaussian couplings of variance `1 / N`. Each learns the incentive of its actions with memory `alpha` and
    plays by a softmax policy at its own temperature, and the least fit agent is replaced, as in the Bak-Sneppen system,
    by a newcomer whose temperature is drawn uniformly on `[0, max_temperature]`. The temperatures evolve to the edge
    between ergodic and frozen learning, the replacement cascades have sizes distributed as `S^(-3/2)`, and the mean
    reward exceeds that of the game at any fixed temperature. With a fixed temperature, no agent is replaced and the
    system is the Sherrington-Kirkpatrick game of Galla and Farmer. The system has the group `agents` of states
    `incentive`, `spin`, `temperature`, `fitness`, and `reward`, and the observables `mean_reward`, `mean_temperature`,
    and `least_fitness`.

    Args:
        n_agents:
            The number of agents `N`.

        memory:
            The weight `alpha` of the latest field in the incentive.

        temperature:
            The temperature of every agent, or one per agent, of the game without replacement, or `None` for the
            evolving game.

        max_temperature:
            The largest temperature of a newcomer, and of the initial temperatures drawn uniformly.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the couplings, the initial actions, and the initial temperatures.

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
        - Lesmana, Feng, Chen, and Lai 2026
        - Bak and Sneppen 1993
        - Sherrington and Kirkpatrick 1975
    """

    _topics = (
        'self-organized criticality',
        'reinforcement learning',
        'spin glass',
        'extremal dynamics',
        'discrete map',
    )

    def __init__(
        self,
        *,
        n_agents: int = 256,
        memory: float = 0.75,
        temperature: npt.ArrayLike | None = None,
        max_temperature: float = 2.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mean_reward', group='agents', variable='reward'),
            Observable('mean_temperature', group='agents', variable='temperature'),
            Observable('least_fitness', group='agents', variable='fitness', kind='min'),
        ),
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
        self.n_agents = n_agents
        self.memory = memory
        self.temperature = temperature
        self.max_temperature = max_temperature

    @staticmethod
    def _get_sk_couplings(n_agents: int, rng: np.random.Generator) -> Array:
        """Return symmetric Gaussian couplings of variance `1 / N` with a zero diagonal."""
        upper = np.triu(rng.normal(0.0, 1.0 / np.sqrt(n_agents), (n_agents, n_agents)), 1)
        return upper + upper.T

    def _build_system(self) -> System:
        """Return the system of the agents and their learning, built from the model constants."""
        rng = check_random_state(self.random_state)
        couplings = self._get_sk_couplings(self.n_agents, rng)
        spins = rng.choice([-1.0, 1.0], size=self.n_agents)
        evolving = self.temperature is None
        if self.temperature is None:
            temperatures = rng.uniform(0.0, self.max_temperature, self.n_agents)
        else:
            temperatures = np.broadcast_to(np.asarray(self.temperature, dtype=float), (self.n_agents,)).copy()
        agents = LearnerElement('agents', spin=spins, temperature=temperatures, n_members=self.n_agents)
        learning = SKLearningInteraction(
            'learning',
            target='agents',
            memory=self.memory,
            max_temperature=self.max_temperature,
            couplings=couplings,
            evolving=evolving,
        )
        return System(self.label, components=[agents, learning])


SYSTEM = 'evolutionary_sk_game'
STEPS = 14999
TRANSIENT = 1500

system = EvolutionarySKGameSystem(memory=0.75, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=50)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)
temperatures = np.asarray(trajectory.get_values('agents.temperature'))
fitness = np.asarray(trajectory.get_values('agents.fitness'))[::3][TRANSIENT // 3 :]
rewards = np.asarray(trajectory.get_values('agents.reward')).mean(axis=1)

# %%
# Selection, cascades, and the edge of ergodicity breaking
# --------------------------------------------------------
# The temperatures should leave their uniform start and gather at low values, as in Fig. 2 of Lesmana et al.
# A replacement starts a cascade of agents whose fitness falls below a threshold `f_0`, the avalanche of the
# Bak-Sneppen system, here with `f_0` at the 97th percentile of the least fitness. Its sizes should follow
# `P(S) ~ S^-3/2`, the exponent of a critical branching process, which Lesmana et al. measure as 1.58. The ergodicity
# coefficient is the median total-variation distance between the reward distribution of one of four independent runs
# of the game without replacement and that of all four, at the evolved temperatures rescaled by `2^k`. It should be
# high for frozen runs at low `k`, near 0 for ergodic runs at high `k`, and in between at the evolved temperatures.

threshold = float(np.quantile(fitness.min(axis=1), 0.97))
sizes = events((fitness < threshold).sum(axis=1), kind='excursions').sizes
fit = fit_law(sizes, kind_params={'discrete': True, 'minimum': 5}, random_state=0)
histogram = distribution(sizes, kind='histogram', kind_params={'bins': 15, 'log': True})
edges, density = histogram.edges, histogram.density
centers, shown = np.sqrt(edges[1:] * edges[:-1]), density > 0
tail = shown & (centers >= 5)
scale = np.exp(np.mean(np.log(density[tail]) + 1.5 * np.log(centers[tail])))

evolved = temperatures[-1]
scales = np.arange(-2, 3)
coefficients = []
for scale in scales:
    runs = [
        EvolutionarySKGameSystem(temperature=evolved * 2.0**scale, random_state=run)
        .prepare()
        .simulate(horizon=300)
        .get_values('agents.reward')
        .mean(axis=1)[150:]
        for run in range(4)
    ]
    distance = ergodicity(np.asarray(runs), kind='distance')
    coefficients.append(distance.ergodicity_distance)

fig, (spread, cascades, edge) = plt.subplots(1, 3, figsize=(14, 4))
spread.hist(temperatures[0], bins=20, range=(0, 2), density=True, alpha=0.5, label='initial')
spread.hist(evolved, bins=20, range=(0, 2), density=True, alpha=0.7, label='evolved')
spread.set_xlabel('temperature T')
spread.set_ylabel('density')
spread.set_title('Selection lowers the temperatures')
spread.legend()
cascades.loglog(
    centers[shown],
    density[shown],
    'o',
    label=f'{sizes.size} cascades, fitted exponent {fit.exponent:.2f}',
)
guide = np.logspace(0, np.log10(centers[shown][-1]), 50)
cascades.loglog(guide, scale * guide**-1.5, color='black', label='S^-3/2')
cascades.set_xlabel('cascade size S')
cascades.set_ylabel('probability density')
cascades.set_title('Replacement cascades of all sizes')
cascades.legend()
edge.plot(scales, coefficients, 'o-')
edge.axvline(0, color='gray', linestyle='--', label='evolved temperatures')
edge.set_xlabel('rescaling k of the temperatures, T 2^k')
edge.set_ylabel('ergodicity coefficient')
edge.set_title(f'At the edge of ergodicity breaking, mean reward {rewards[TRANSIENT:].mean():.3f}')
edge.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must: the couplings are symmetric of variance `1 / N`, the
# least fit agent alone gets a new temperature, and the evolved agents reach low temperatures, cascades of
# exponent 3/2, and a reward above every fixed temperature.

check_system(EvolutionarySKGameSystem(memory=0.75, random_state=0))
built = EvolutionarySKGameSystem(n_agents=400, random_state=0).prepare().system_
couplings = built.components[1].couplings
assert np.array_equal(couplings, couplings.T)
assert np.all(np.diag(couplings) == 0)
assert math.isclose(couplings[np.triu_indices(400, 1)].var() * 400, 1.0, rel_tol=0.05)
temperatures = np.asarray(built.components[0].temperature)
assert temperatures.min() >= 0
assert temperatures.max() <= 2
fixed = EvolutionarySKGameSystem(n_agents=10, temperature=0.3).prepare().system_
assert not fixed.components[1].evolving
assert np.all(np.asarray(fixed.components[0].temperature) == 0.3)
run = EvolutionarySKGameSystem(n_agents=32, random_state=0).prepare().simulate(horizon=10)
temperatures = np.asarray(run.get_values('agents.temperature'))
fitness = np.asarray(run.get_values('agents.fitness'))
for step in (3, 6, 9):
    changed = np.flatnonzero(temperatures[step + 1] != temperatures[step])
    assert changed.tolist() == [int(np.argmin(fitness[step]))]
assert np.array_equal(temperatures[5], temperatures[4])
steps, transient, seed = 51_000, 3_000, 1
evolved = EvolutionarySKGameSystem(memory=0.75, random_state=seed).prepare().simulate(horizon=np.arange(steps + 1.0))
temperatures = np.asarray(evolved.get_values('agents.temperature'))
assert np.median(temperatures[-1]) < 0.5 < np.median(temperatures[0])
fitness = np.asarray(evolved.get_values('agents.fitness'))[::3][transient // 3 :]
threshold = np.quantile(fitness.min(axis=1), 0.97)
cascades = events((fitness < threshold).sum(axis=1), kind='excursions').sizes
assert abs(fit_law(cascades, kind_params={'minimum': 5, 'discrete': True}, random_state=0).exponent - 1.5) <= 0.15
reward = np.asarray(evolved.get_values('agents.reward'))[steps // 2 :].mean()
for temperature in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
    fixed = EvolutionarySKGameSystem(temperature=temperature, random_state=seed).prepare()
    run = fixed.simulate(horizon=np.arange(3_001.0))
    assert reward > np.asarray(run.get_values('agents.reward'))[1_500:].mean(), temperature
