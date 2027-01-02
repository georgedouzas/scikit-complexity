"""Interactions that the tests of the interactions share, written on the hooks of `BaseInteraction`."""

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, cast

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, exp, oo
from sage.sets.real_set import RealSet
from scipy.special import softmax

from skcomplex import Tags
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm, JumpTerm, NoiseTerm, RateTerm, UpdateTerm
from skcomplex.components.laws.utils import draw, where
from skcomplex.components.spaces import BaseSpace
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.systems import Interaction

VOTE_RULES = ('logit',)
VOTE_STEPS = ('jump', 'neighbor')
REACTION_MODES: dict[str, tuple[type[BaseTerm], ...]] = {
    'rate': (RateTerm,),
    'jump': (JumpTerm,),
    'langevin': (RateTerm, NoiseTerm),
}


class VoteInteraction(Interaction):
    """Vote by which every member of the target picks an option with weights `exp(intensity * utility)`.

    It revises with the probability `activity`, through update laws without a schedule and through a rule that walks
    the agents with one. The rule is `'logit'` or a frozen dataclass a subclass handles, and the step `'neighbor'`
    and the candidates of a grid need the cells of a grid.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (UpdateTerm,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: str,
        state: str = 's',
        options: Sequence[float] = (0.0, 1.0),
        utility: Callable[..., float | Expression] | None = None,
        rule: object = 'logit',
        intensity: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        activity: Annotated[float, RealSet.closed(0, 1)] = 1.0,
        schedule: str | None = None,
        step: str = 'jump',
        candidates: object = 'all',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.options = options
        self.utility = utility
        self.rule = rule
        self.intensity = intensity
        self.activity = activity
        self.schedule = schedule
        self.step = step
        self.candidates = candidates

    def _check(self) -> None:
        """Raise an error for an unknown rule or step."""
        super()._check()
        self._check_variant('rule', self.rule, VOTE_RULES, custom=True)
        self._check_variant('step', self.step, VOTE_STEPS)

    def _check_space(self, space: BaseSpace | None) -> None:
        """Raise an error for the step `'neighbor'` or candidates of a grid in a continuous space."""
        if self.step == 'neighbor':
            self._check_grid('step', self.step, space, "the step 'jump'")
        self._check_partners(self.candidates, space)

    def _get_utility(self, *arguments: object) -> object:
        """Return the utility of an option, the option itself without a utility."""
        return arguments[-1] if self.utility is None else self.utility(*arguments)

    def _draw_symbolic(self, namespace: SimpleNamespace) -> Expression:
        """Return the option a member draws, as a symbolic expression of the namespace."""
        if self.rule != 'logit':
            raise self._get_variant_error(self.rule, 'rule', '_draw_symbolic')
        intensity = self._get_constant_symbol('intensity', namespace)
        weights = [exp(intensity * SR(self._get_utility(namespace, option))) for option in self.options]
        index = draw(f'{self.state}_option', 'categorical', weights=weights)
        return sum((where(index == position, option, 0) for position, option in enumerate(self.options)), SR(0))

    def _draw_agent(self, agent: AgentViewProtocol, system: SystemViewProtocol, intensity: float) -> float:
        """Return the option an agent draws by the rule."""
        if self.rule != 'logit':
            raise self._get_variant_error(self.rule, 'rule', '_draw_agent')
        utilities = np.array([float(cast(float, self._get_utility(agent, system, option))) for option in self.options])
        return float(self.options[int(system.random_state.choice(len(self.options), p=softmax(intensity * utilities)))])

    def _get_vote(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> float | None:
        """Return the option an agent draws if it revises in this step, or `None` for it to keep its own."""
        activity = self._get_constant_value('activity', system)
        if activity < 1 and system.random_state.random() >= activity:
            return None
        return self._draw_agent(agent, system, self._get_constant_value('intensity', system))

    def _set_vote(self, agent: AgentViewProtocol, option: float | None) -> None:
        """Set the state of an agent to the option it draws, if any."""
        if option is not None:
            setattr(agent, self.state, option)

    def _vote(self, system: SystemViewProtocol) -> None:
        """Set the state of every revising agent by the schedule."""
        self._update_agents(system, str(self.schedule), self._get_vote, self._set_vote)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the agents with a schedule, or else the update of the state of every revising member."""
        super()._prepare(context)
        if self.schedule is not None:
            self.laws_ = [DynamicLaw(target=context, update=self._vote)]
            return
        state = getattr(self._get_member(context, 'target'), self.state)
        revised = where(
            draw(f'{self.state}_activity', 'uniform') < self._get_constant_symbol('activity', context),
            self._draw_symbolic(context),
            state,
        )
        self.laws_ = [DynamicLaw(target=state, update=revised)]


class ConversionInteraction(Interaction):
    """Conversion of reactants of the target into products, as rates, jumps, or Langevin laws by the mode."""

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (RateTerm, NoiseTerm, JumpTerm)

    def __init__(
        self,
        label: str,
        *,
        target: str,
        reactants: Mapping[str | tuple[str, str], int],
        products: Mapping[str | tuple[str, str], int] | None = None,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.reactants = reactants
        self.products = products
        self.mode = mode

    def _get_tags(self) -> Tags:
        """Return the tags of the laws of the mode."""
        return self._get_variant_tags(REACTION_MODES[self.mode])

    def _prepare(self, context: SimpleNamespace) -> None:
        """Read the target whole, so the laws name it, and set no law."""
        super()._prepare(context)
        context.get_value(self.target)
        self.laws_: list[BaseTerm] = []


class DescentInteraction(Interaction):
    """Descent of the states of the target down the gradient of a potential."""

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (RateTerm,)

    def __init__(
        self,
        label: str,
        *,
        target: str,
        coordinates: tuple[str, ...],
        potential: Callable[[SimpleNamespace], object],
    ) -> None:
        super().__init__(label)
        self.target = target
        self.coordinates = coordinates
        self.potential = potential

    def _prepare(self, context: SimpleNamespace) -> None:
        """Hold every coordinate of the target still, so the laws name the target."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(target=context.get_value(f'{self.target}.{name}'), rate=0.0) for name in self.coordinates
        ]
