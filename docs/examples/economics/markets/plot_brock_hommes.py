"""
# Brock-Hommes heuristic switching

Traders forecast the price of a risky asset either as fundamentalists, who expect the fundamental value, or as trend
chasers, who extrapolate the last deviation, and switch towards the heuristic that earned more. When traders switch
fast enough, the price no longer settles at its fundamental value but fluctuates around it in bubbles and crashes.
"""

# %%
# Two hundred traders choose a heuristic every step by a logit choice of intensity `beta` on its last realised profit.
# The fundamentalist heuristic costs `C = 1`, the trend chasers extrapolate with `g = 1.2`, and the riskless return is
# `R = 1.1`. A market maker clears the deviation of the price from the fundamental at `R x_t = sum_h n_h f_h + eps`,
# with a small noise of standard deviation 0.01. The blueprint shows the deviation for `beta = 6`, above the critical
# intensity.

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet
from scipy.special import expit

from shared.checks import check_system
from shared.economics.forecasting import heuristics
from shared.economics.learning import PayoffLearningInteraction
from shared.economics.policy import PolicyRuleInteraction
from shared.general.agents import ChoiceInteraction
from skcomplex.components.elements import Element
from skcomplex.components.types import AgentViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

PREDICTORS = ('fundamentalist', 'trend')
PRICING = 'pricing'


class HeuristicTraderView(AgentViewProtocol, Protocol):
    """Trader as the rules see it.

    It holds its heuristic `predictor` and the last fitness of every heuristic.
    """

    predictor: float
    fundamentalist_fitness: float
    trend_fitness: float


class HeuristicTraderElement(Element):
    """Trader who holds the index of the forecasting heuristic in use.

    The index is 0 for the fundamentalist and 1 for the trend. The trader scores every heuristic by its last realised
    fitness, `fundamentalist_fitness` and `trend_fitness`, which a reinforcement of rate 1 sets every step and a logit
    choice reads.

    Args:
        label:
            The label of the agent or group.

        predictor:
            The index of the heuristic in use.

        fundamentalist_fitness:
            The last realised fitness of the fundamentalist heuristic.

        trend_fitness:
            The last realised fitness of the trend heuristic.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        predictor: Annotated[object, NN] = 0.0,
        fundamentalist_fitness: object = 0.0,
        trend_fitness: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.predictor = predictor
        self.fundamentalist_fitness = fundamentalist_fitness
        self.trend_fitness = trend_fitness

    @staticmethod
    def get_fitness(agent: HeuristicTraderView, system: SystemView, option: float) -> float:
        """Return the score of a heuristic of a trader, its last realised fitness.

        Args:
            agent:
                The trader.

            system:
                The system view of the choice.

            option:
                The index of the heuristic.

        Returns:
            fitness:
                The last realised fitness of the heuristic.
        """
        return float(getattr(agent, f'{PREDICTORS[int(option)]}_fitness'))

    @staticmethod
    def get_realised_fitness(agent: HeuristicTraderView, system: SystemView, index: int) -> float:
        """Return the fitness of a heuristic that the market maker reported last.

        It is zero before the first report.

        Args:
            agent:
                The trader.

            system:
                The system view of the reinforcement.

            index:
                The index of the heuristic.

        Returns:
            fitness:
                The last reported fitness of the heuristic.
        """
        reported = system.get_history(f'{PRICING}.fitness_{PREDICTORS[index]}', 1)
        return float(reported[-1]) if len(reported) else 0.0


class HeuristicPricingInteraction(PolicyRuleInteraction[SystemView]):
    """Market maker that clears the risky asset.

    It clears at the price where the mean forecast of the traders is met. The deviation `x` of the price from its
    fundamental value clears at `R x_t = sum_h n_h f_h + eps_t`, where `n_h` is the share of traders using heuristic
    `h`. The fundamentalists forecast the fundamental, `f = 0`, and the trend chasers extrapolate the last deviation,
    `f = g x_{t-1}`, both as `heuristics.fundamental` with a reversion of 0 and `g`. The realised fitness of a heuristic
    is the profit of its last forecast, `(x_t - R x_{t-1}) (f_h(t - 1) - R x_{t-1}) / (a sigma^2)`, minus its cost.

    Args:
        label:
            The label of the institution.

        phase:
            The phase the institution clears in.

        traders:
            The path of the group of traders.

        rate:
            The gross return `R` of the riskless asset.

        strength:
            The extrapolation `g` of the trend chasers.

        cost:
            The cost of the fundamentalist heuristic.

        risk:
            The risk aversion times the variance of returns, `a sigma^2`.

        noise:
            The standard deviation of the noise of the price.

        initial:
            The initial deviation of the price from its fundamental value.
    """

    _reports: ClassVar[tuple[str, ...]] = ('deviation', 'trend_share', 'fitness_fundamentalist', 'fitness_trend')

    def __init__(
        self,
        label: str,
        *,
        phase: str = '',
        traders: Role,
        rate: Annotated[float, RealSet.open(0, oo)] = 1.1,
        strength: float = 1.2,
        cost: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        risk: Annotated[float, RealSet.open(0, oo)] = 1.0,
        noise: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        initial: float = 0.1,
    ) -> None:
        super().__init__(label, phase=phase)
        self.traders = traders
        self.rate = rate
        self.strength = strength
        self.cost = cost
        self.risk = risk
        self.noise = noise
        self.initial = initial

    def _act(self, system: SystemView) -> None:
        """Clear the price from the forecasts of the traders' heuristics.

        It also reports the fitnesses.

        Args:
            system:
                The system view of the institution.
        """
        rate, strength = system.get_parameter('rate'), system.get_parameter('strength')
        state = system.storage.get('market')
        if not isinstance(state, tuple):
            state = ((system.get_parameter('initial'),), None)
        last, previous = state
        history = list(last)
        forecasts = np.array(
            [heuristics.fundamental(history), heuristics.fundamental(history, fundamental=0.0, reversion=strength)],
        )
        traders = cast(list[HeuristicTraderView], system.get_agents('traders'))
        share = float(np.mean([trader.predictor for trader in traders])) if traders else 0.0
        price = (
            float(forecasts @ [1 - share, share] + system.random_state.normal(0.0, system.get_parameter('noise')))
            / rate
        )
        excess = price - rate * history[-1]
        if previous is None:
            fitness = np.zeros(len(PREDICTORS))
        else:
            fitness = excess * (previous - rate * history[-1]) / system.get_parameter('risk')
        fitness -= [system.get_parameter('cost'), 0.0]
        system.storage['market'] = ((history[-1], price), forecasts)
        system.report('deviation', price)
        system.report('trend_share', share)
        for name, value in zip(PREDICTORS, fitness, strict=True):
            system.report(f'fitness_{name}', value)


class BrockHommesSystem(BaseSystem):
    """Brock and Hommes' asset market.

    Traders switch between fundamentalists and trend chasers. Every step the traders score every heuristic by its last
    realised fitness and choose a heuristic by a logit choice of intensity `beta` on its last realised fitness, and the
    market maker clears the deviation of the price from the fundamental at `R x_t = sum_h n_h f_h`. The fundamental
    steady state is stable while the share of trend chasers there, `1 / (1 + exp(-beta C))`, is below `R / g`, and
    beyond the critical intensity `beta* = ln(R / (g - R)) / C` the price fluctuates persistently around the
    fundamental.

    The system has the group `traders`, their scores `learning` and choice `choice`, and the institution `pricing`,
    whose reporters are the deviation of the price `pricing.deviation`, the share of trend chasers
    `pricing.trend_share`, and the fitnesses `pricing.fitness_fundamentalist` and `pricing.fitness_trend`.

    Args:
        n_traders:
            The number of traders.

        intensity:
            The intensity of choice `beta`.

        rate:
            The gross return `R` of the riskless asset.

        strength:
            The extrapolation `g` of the trend chasers.

        cost:
            The cost `C` of the fundamentalist heuristic.

        risk:
            The risk aversion times the variance of returns, `a sigma^2`.

        noise:
            The standard deviation of the noise of the price.

        initial:
            The initial deviation of the price from its fundamental value.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Brock and Hommes 1998
    """

    _topics = ('asset pricing', 'heuristics', 'bounded rationality', 'agents')

    def __init__(
        self,
        *,
        n_traders: int = 1000,
        intensity: float = 1.0,
        rate: float = 1.1,
        strength: float = 1.2,
        cost: float = 1.0,
        risk: float = 1.0,
        noise: float = 0.01,
        initial: float = 0.1,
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
        self.n_traders = n_traders
        self.intensity = intensity
        self.rate = rate
        self.strength = strength
        self.cost = cost
        self.risk = risk
        self.noise = noise
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        traders = HeuristicTraderElement('traders', n_members=self.n_traders)
        learning = PayoffLearningInteraction(
            'learning',
            target='traders',
            scores=tuple(f'{name}_fitness' for name in PREDICTORS),
            payoff=HeuristicTraderElement.get_realised_fitness,
            rate=1.0,
            schedule='synchronous',
            phase='learning',
        )
        choice = ChoiceInteraction(
            'choice',
            target='traders',
            state='predictor',
            options=(0, 1),
            utility=HeuristicTraderElement.get_fitness,
            intensity=self.intensity,
            schedule='synchronous',
            phase='choice',
        )
        pricing = HeuristicPricingInteraction(
            PRICING,
            traders='traders',
            phase='pricing',
            rate=self.rate,
            strength=self.strength,
            cost=self.cost,
            risk=self.risk,
            noise=self.noise,
            initial=self.initial,
        )
        return System(
            self.label,
            elements=[traders],
            interactions=[learning, choice, pricing],
            solver=MesaSolver(
                phases={
                    'learning': {'laws': ['learning']},
                    'choice': {'laws': ['choice']},
                    'pricing': {'laws': ['pricing']},
                },
            ),
        )


SYSTEM = 'brock_hommes'
RATE, STRENGTH, COST, NOISE = 1.1, 1.2, 1.0, 0.01

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(
        origin='/reporters',
        contents=['/reporters/pricing.deviation'],
        name='price deviation x',
        axis_x=rrb.TimeAxis(view_range=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    BrockHommesSystem(n_traders=200, intensity=6.0, random_state=0)
    .prepare()
    .simulate(horizon=100, observers=[observer])
)

# %%
# Bifurcation with the intensity of choice
# ----------------------------------------
# With infinitely many traders the shares are the logit probabilities and the deviation follows the Brock-Hommes
# map. At the fundamental steady state the share of trend chasers is `1 / (1 + exp(-beta C))`, which makes it unstable
# once it exceeds `R / g`, beyond `beta* = ln(R / (g - R)) / C`, about 2.4. The bifurcation diagram plots the
# deviations the noisy map visits for every `beta`: a narrow band around zero below `beta*`, and above it cycles of
# bubbles and crashes that widen with `beta`. The spread of the simulated deviations, at a few intensities, should
# follow it.


def mean_field(intensity, steps=600, seed=1):
    """Return the deviations of the Brock-Hommes map with infinitely many traders."""
    rng = np.random.default_rng(seed)
    history, previous, fitness, deviations = 0.1, None, np.zeros(2), []
    for _ in range(steps):
        share = expit(intensity * (fitness[1] - fitness[0]))
        forecasts = np.array([0.0, STRENGTH * history])
        price = (forecasts @ [1 - share, share] + rng.normal(0.0, NOISE)) / RATE
        fitness = np.zeros(2) if previous is None else (price - RATE * history) * (previous - RATE * history)
        fitness = fitness - [COST, 0.0]
        previous, history = forecasts, price
        deviations.append(price)
    return np.array(deviations)


critical = np.log(RATE / (STRENGTH - RATE)) / COST
intensities = np.linspace(0.0, 8.0, 81)
samples = {intensity: mean_field(intensity)[-300:] for intensity in intensities}
simulated = {
    intensity: BrockHommesSystem(n_traders=200, intensity=intensity, random_state=0)
    .prepare()
    .simulate(horizon=100)
    .get_values(
        'pricing.deviation',
    )[-50:]
    for intensity in (1.0, 2.0, 4.0, 6.0)
}
fig, (diagram, spread) = plt.subplots(1, 2, figsize=(11, 4))
for intensity, values in samples.items():
    diagram.plot(np.full(len(values), intensity), values, ',', color='black', alpha=0.4)
diagram.axvline(critical, color='C0', linestyle='--', label='beta*')
diagram.set_xlabel('intensity of choice beta')
diagram.set_ylabel('deviation x')
diagram.set_title('Bifurcation diagram of the mean-field map')
diagram.legend()
spread.plot(intensities, [values.std() for values in samples.values()], color='black', label='mean-field map')
spread.plot(list(simulated), [values.std() for values in simulated.values()], 'o', color='C1', label='200 traders')
spread.axvline(critical, color='C0', linestyle='--', label='beta*')
spread.set_xlabel('intensity of choice beta')
spread.set_ylabel('standard deviation of x')
spread.set_title('The fundamental loses stability at beta*')
spread.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must, and the price settles at the fundamental for a low intensity of choice and
# fluctuates for a high one, as the mean-field map with infinitely many traders does.


def _mean_field(intensity, steps, *, rate=1.1, strength=1.2, cost=1.0, noise=0.01, initial=0.1):
    """Return the deviations of the Brock-Hommes map with infinitely many traders and the same noise level."""
    rng = np.random.default_rng(1)
    history, previous, fitness, deviations = initial, None, np.zeros(2), []
    for _ in range(steps):
        share = expit(intensity * (fitness[1] - fitness[0]))
        forecasts = np.array([0.0, strength * history])
        price = (forecasts @ [1 - share, share] + rng.normal(0.0, noise)) / rate
        fitness = np.zeros(2) if previous is None else (price - rate * history) * (previous - rate * history)
        fitness = fitness - [cost, 0.0]
        previous, history = forecasts, price
        deviations.append(price)
    return np.array(deviations)


check_system(BrockHommesSystem(n_traders=200, intensity=6.0, random_state=0))

spreads = {}
for intensity in (1.0, 6.0):
    built = BrockHommesSystem(n_traders=200, intensity=intensity).prepare().system_
    deviations = built.set_params(random_state=0).prepare().simulate(horizon=120).get_values('pricing.deviation')
    spreads[intensity] = (deviations[-50:].std(), _mean_field(intensity, 400)[-200:].std())
assert max(spreads[1.0]) < 0.1
assert min(spreads[6.0]) > 0.3
