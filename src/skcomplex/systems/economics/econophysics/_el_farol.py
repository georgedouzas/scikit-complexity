"""Econophysics systems: Arthur's El Farol bar problem of inductive reasoning."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MesaSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state
from ...general.agents import ChoiceInteraction
from ..common.forecasting import heuristics
from ..common.learning import PayoffLearningInteraction

N_SEEDED_WEEKS = 10
MAX_ATTENDANCE = 100.0
OBSERVABLES = (Observable('attendance', group='patrons', variable='attends', kind='sum'),)


class PatronView(AgentViewProtocol, Protocol):
    """Patron as the rules of the bar see it.

    It reads its `forecast` and whether it `attends`.
    """

    forecast: float
    attends: float


class PredictorPoolView(AgentViewProtocol, Protocol):
    """Pool of predictors as the rules of the bar see it.

    It holds the `forecasts` and the `errors` of its predictors.
    """

    forecasts: Array
    errors: Array


def _lag(history: Array, weeks: int) -> float:
    """Return the attendance a number of weeks ago.

    It detects cycles of that period.
    """
    return float(history[-weeks])


def _average(history: Array, weeks: int) -> float:
    """Return the mean attendance of the last weeks."""
    return float(np.mean(history[-weeks:]))


def _fitted_trend(history: Array, weeks: int) -> float:
    """Return the next value of the least squares line through the last weeks."""
    slope, intercept = np.polyfit(np.arange(weeks), history[-weeks:], 1)
    return float(slope * weeks + intercept)


PREDICTORS: tuple[tuple[Callable[..., float], Mapping[str, float]], ...] = (
    *((_lag, {'weeks': weeks}) for weeks in range(1, 7)),
    *((_average, {'weeks': weeks}) for weeks in (2, 3, 4, 5, 6, 8, 10)),
    *((_fitted_trend, {'weeks': weeks}) for weeks in (3, 4, 5, 6, 8, 10)),
    *((heuristics.trend, {'strength': strength}) for strength in (0.25, 0.5, 1.0)),
    (heuristics.anchoring, {}),
    *((heuristics.fundamental, {'fundamental': level, 'reversion': -1.0}) for level in range(40, 75, 5)),
    *((heuristics.fundamental, {'fundamental': level, 'reversion': 0.5}) for level in range(30, 95, 5)),
    *((heuristics.fundamental, {'fundamental': level, 'reversion': -0.5}) for level in (55, 60, 65)),
)


def forecasts(history: npt.ArrayLike) -> Array:
    """Return the forecast of next week's attendance of every predictor of the pool.

    It lies between 0 and 100.

    Args:
        history:
            The past attendances, the last one last, at least ten of them.

    Returns:
        forecasts:
            One forecast per predictor of the pool.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import forecasts
        >>> forecasts([60.0] * 10)[:3].tolist()
        [60.0, 60.0, 60.0]
    """
    values = np.asarray(history, dtype=float)
    predicted = [function(values, **arguments) for function, arguments in PREDICTORS]
    return np.clip(predicted, 0.0, MAX_ATTENDANCE)


class PredictorPoolElement(Element):
    """Pool of Arthur's predictors that the patrons share.

    It holds the forecast and the accuracy of every predictor. The accuracy of a predictor depends only on the history
    of attendance, the observable `attendance` of the run, so one member holds it for every patron. Every week
    `ForecastingInteraction` forecasts the attendance with every predictor, and a `PayoffLearningInteraction` moves the
    error of every predictor towards its last absolute error, a discounted mean of the errors.

    Args:
        label:
            The label of the agent or group.

        forecasts:
            The forecast of next week's attendance by every predictor of the pool.

        errors:
            The discounted mean absolute error of every predictor of the pool.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import PredictorPoolElement
        >>> PredictorPoolElement('pool', n_members=1).n_members
        1
    """

    def __init__(
        self,
        label: str,
        *,
        forecasts: npt.ArrayLike = 0.0,
        errors: npt.ArrayLike = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.forecasts = forecasts
        self.errors = errors


class ForecastingInteraction(Interaction):
    """Forecasts of next week's attendance by every predictor of the pool of the El Farol bar.

    Every week the pool forecasts the attendance with every predictor, from ten random weeks it draws at the first week
    followed by the attendances of the observable `attendance` of the run.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the pool.

        phase:
            The phase the pool forecasts in.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import ForecastingInteraction
        >>> ForecastingInteraction('forecasting', target='pool').phase
        'forecast'
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    _attendance: ClassVar[str] = 'attendance'

    def __init__(self, label: str, *, target: Role, phase: str | None = 'forecast') -> None:
        super().__init__(label)
        self.target = target
        self.phase = phase

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forecast of the pool as its rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._forecast, phase=self.phase)]

    def _get_history(self, system: SystemView) -> Array:
        """Return the attendances, after ten random weeks drawn at the first week."""
        seeded = system.storage.get('seeded')
        if not isinstance(seeded, np.ndarray):
            seeded = system.random_state.integers(0, int(MAX_ATTENDANCE) + 1, N_SEEDED_WEEKS).astype(float)
            system.storage['seeded'] = seeded
        return np.concatenate([seeded, system.get_history(self._attendance)])

    def _forecast(self, agent: PredictorPoolView, system: SystemView) -> None:
        """Forecast next week's attendance with every predictor of the pool.

        Args:
            agent:
                The pool.

            system:
                The system.
        """
        agent.forecasts = forecasts(self._get_history(system))

    @staticmethod
    def _get_error(agent: PredictorPoolView, system: SystemView, index: int) -> float:
        """Return the absolute error of a predictor last week.

        Before the first attendance, it is its error so far.

        Args:
            agent:
                The pool.

            system:
                The system view of the rule that reads the error.

            index:
                The index of the predictor in the pool.

        Returns:
            error:
                The absolute error of the forecast of the predictor.
        """
        attendance = system.get_history(ForecastingInteraction._attendance)
        if not len(attendance):
            return float(np.ravel(agent.errors)[index])
        return float(abs(np.ravel(agent.forecasts)[index] - attendance[-1]))


class PatronElement(Element):
    """Patron of the El Farol bar.

    It forecasts the attendance with its most accurate predictor, by the rule of `PredictingInteraction`, which holds
    the few predictors of the pool every patron uses. A choice then sends the patron to the bar when the forecast is
    below the capacity, which the choice holds.

    Args:
        label:
            The label of the agent or group.

        forecast:
            The last forecast of the patron's most accurate predictor.

        attends:
            Whether the patron went to the bar this week, 1 or 0.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import PatronElement
        >>> PatronElement('patrons', forecast=60.0, n_members=100).n_members
        100
    """

    def __init__(
        self,
        label: str,
        *,
        forecast: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        attends: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.forecast = forecast
        self.attends = attends


class PredictingInteraction(Interaction):
    """Forecast of every patron of the El Farol bar with its most accurate predictor.

    Every patron forecasts with the predictor of smallest error in the pool among those it holds.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of patrons.

        pool:
            The path of the pool of predictors.

        phase:
            The phase the patrons predict in.

        predictors:
            The bit mask of the predictors of the pool that every patron holds, a set bit for every predictor.

    Examples:
        >>> from skcomplex.systems.economics.econophysics import PredictingInteraction
        >>> PredictingInteraction('predicting', target='patrons', pool='pool').pool
        'pool'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        pool: Role,
        phase: str | None = 'predict',
        predictors: Annotated[npt.ArrayLike, PerMember('target'), NN] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.pool = pool
        self.phase = phase
        self.predictors = predictors

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forecast of every patron as its rule.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._predict, phase=self.phase)]

    def _predict(self, agent: PatronView, system: SystemView) -> None:
        """Forecast the attendance with the most accurate predictor held.

        Args:
            agent:
                The patron.

            system:
                The system.
        """
        pool = cast(list[PredictorPoolView], system.get_agents('pool'))[0]
        errors, predicted = np.ravel(pool.errors), np.ravel(pool.forecasts)
        mask = int(system.get_parameter('predictors', agent))
        held = [index for index in range(len(PREDICTORS)) if mask >> index & 1]
        agent.forecast = float(predicted[held[int(np.argmin(errors[held]))]])


class ElFarolSystem(BaseSystem):
    """Arthur's El Farol bar problem.

    Its attendance self-organizes around the capacity. Every patron holds a random set of predictors of next week's
    attendance, drawn from a pool of 46, and acts on its currently most accurate one, going when it forecasts room in
    the bar. The attendance is random-looking, yet its mean settles near the capacity. The patrons read the past
    attendances from the observable `attendance` of the run, which the catalog lists, so a run passes it in
    `observables`.

    The system has the group `patrons`, the one-member group `pool` of the forecasts and the errors of the predictors,
    the reinforcement `scoring` of the errors, and the choice `choice` to go when the forecast is below the capacity of
    the patrons.

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

    Args:
        n_agents:
            The number of patrons.

        capacity:
            The attendance above which the bar is too crowded to enjoy.

        n_predictors:
            The number of predictors every patron holds.

        discount:
            The weight of past errors in the accuracy of a predictor.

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
        - Arthur 1994
        - Yakovenko and Rosser 2009
        - Carmichael and Hadzikadic 2019 ch. 9

    Examples:
        >>> from skcomplex.systems.economics.econophysics import ElFarolSystem
        >>> ElFarolSystem(n_agents=10).prepare().system_.elements[0].n_members
        10
    """

    _horizon = 200.0

    _topics = ('el farol', 'agents', 'inductive reasoning', 'bounded rationality')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        capacity: float = 60.0,
        n_predictors: int = 6,
        discount: float = 0.9,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.capacity = capacity
        self.n_predictors = n_predictors
        self.discount = discount

    @staticmethod
    def _get_utility(agent: PatronView, system: SystemView, option: float) -> float:
        """Return the utility of going, positive when the forecast is below the `capacity` of the choice."""
        return option if agent.forecast < system.get_parameter('capacity') else -option

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        masks = [
            float(sum(1 << int(index) for index in rng.choice(len(PREDICTORS), self.n_predictors, replace=False)))
            for _ in range(self.n_agents)
        ]
        patrons = PatronElement('patrons', n_members=self.n_agents)
        pool = PredictorPoolElement(
            'pool',
            forecasts=np.zeros((1, len(PREDICTORS))),
            errors=np.zeros((1, len(PREDICTORS))),
            n_members=1,
        )
        scoring = PayoffLearningInteraction(
            'scoring',
            target='pool',
            scores='errors',
            payoff=ForecastingInteraction._get_error,
            rate=1 - self.discount,
            schedule='synchronous',
            phase='learn',
        )
        choice = ChoiceInteraction(
            'choice',
            target='patrons',
            state='attends',
            options=(0.0, 1.0),
            utility=self._get_utility,
            rule='best',
            schedule='synchronous',
            phase='decide',
            params={'capacity': self.capacity},
        )

        return System(
            self.label,
            elements=[patrons, pool],
            interactions=[
                scoring,
                ForecastingInteraction('forecasting', target='pool'),
                PredictingInteraction('predicting', target='patrons', pool='pool', predictors=masks),
                choice,
            ],
            solver=MesaSolver(phases={name: {} for name in ('learn', 'forecast', 'predict', 'decide')}),
        )
