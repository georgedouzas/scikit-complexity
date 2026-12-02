"""Food security systems: the rice production of a country.

It is set against the requirement of its growing population.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, oo, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from ....core import Tags
from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, NoiseLaw, RateLaw
from ....core.components.laws.utils import series
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Quantity, Role

INPUT_EFFECT = ((0.0, 0.25, 0.5, 0.75, 1.0, 1.5), (0.3, 0.45, 0.58, 0.68, 0.75, 0.8))
LEARNING_EFFECT = ((0.0, 0.25, 0.5, 0.75, 1.0), (0.0, 0.4, 0.7, 0.9, 1.0))
TONNES_PER_KG = 1e-3


def _get_input_ratio(s: SimpleNamespace) -> Expression:
    """Return the input ratio.

    It is the fraction of the recommended inputs that the farmers apply.
    """
    return s.bio_fraction + (1 - s.bio_fraction) * (s.subsidy + (1 - s.subsidy) * s.farmer_inputs)


class RiceSectorElement(Element):
    """Rice sector of a country.

    It holds its land, population, and the factors of the productivity of its rice land. The suitable land is developed
    into rice area and the rice area is discarded, and the population grows exponentially, through transfers within the
    sector of the system. Research raises the potential yield towards a limit, chemical fertiliser degrades the soil and
    fallow regenerates it, and training improves the farming practice through a learning table. The training, the share
    of bio-fertiliser, and the cropping intensity relax towards their targets through relaxation interactions of the
    system, which read the targets and times of the sector.

    Args:
        label:
            The label of the sector.

        available_land:
            The initial land suitable for rice and not yet developed.

        rice_area:
            The initial rice area.

        population:
            The initial population.

        potential:
            The initial potential yield.

        soil_quality:
            The initial soil quality, from 0 to 1.

        practice:
            The initial quality of the farming practice, from 0 to 1.

        training:
            The initial coverage of the farmers by training and extension, from 0 to 1.

        bio_fraction:
            The initial share of bio-fertiliser in the inputs.

        cropping_intensity:
            The initial number of crops per year on the rice area.

        conversion_time:
            The time to develop the suitable land.

        discard_rate:
            The fraction of the rice area discarded per year.

        growth_rate:
            The growth rate of the population.

        consumption:
            The rice consumption per capita, in kilograms per year.

        milling_rate:
            The share of paddy that milling turns into rice.

        subsidy:
            The share of the recommended fertiliser that the subsidy pays for.

        farmer_inputs:
            The share of the unsubsidised fertiliser that the farmers buy.

        research:
            The funding of research for high-yielding varieties, relative to its normal level.

        potential_limit:
            The potential yield that research approaches.

        research_time:
            The time research takes to reach the limit at its normal funding.

        regeneration_time:
            The time fallow takes to regenerate the soil.

        degradation:
            The rate at which chemical fertiliser degrades the soil.

        learning_time:
            The time training takes to improve the practice.

        training_target:
            The target coverage of training and extension.

        extension_time:
            The time the training takes to reach its target.

        bio_target:
            The target share of bio-fertiliser.

        transition_time:
            The time the share of bio-fertiliser takes to reach its target.

        intensity_target:
            The target cropping intensity.

        implementation_time:
            The time the cropping intensity takes to reach its target.

    Examples:
        >>> from skcomplex.systems.economics.resources import RiceSectorElement
        >>> RiceSectorElement('rice', subsidy=0.5).subsidy
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        available_land: Annotated[object, RealSet.closed_open(0, oo), Quantity('land')] = 0.088,
        rice_area: Annotated[object, RealSet.closed_open(0, oo), Quantity('land')] = 0.680647,
        population: Annotated[object, RealSet.closed_open(0, oo), Quantity('people')] = 18.1024,
        potential: Annotated[object, RealSet.closed_open(0, oo)] = 6.0,
        soil_quality: Annotated[object, RealSet.closed_open(0, oo)] = 0.99,
        practice: Annotated[object, RealSet.closed_open(0, oo)] = 0.61,
        training: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        bio_fraction: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        cropping_intensity: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        conversion_time: Annotated[object, RealSet.open(0, oo)] = 8.0,
        discard_rate: Annotated[object, RealSet.closed_open(0, oo)] = 0.0085,
        growth_rate: object = 0.021,
        consumption: Annotated[object, RealSet.closed_open(0, oo)] = 80.0,
        milling_rate: Annotated[object, RealSet.closed_open(0, oo)] = 0.65,
        subsidy: Annotated[object, RealSet.closed_open(0, oo)] = 0.67,
        farmer_inputs: Annotated[object, RealSet.closed_open(0, oo)] = 0.3,
        research: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        potential_limit: Annotated[object, RealSet.open(0, oo)] = 10.0,
        research_time: Annotated[object, RealSet.open(0, oo)] = 20.0,
        regeneration_time: Annotated[object, RealSet.open(0, oo)] = 10.0,
        degradation: Annotated[object, RealSet.closed_open(0, oo)] = 0.002,
        learning_time: Annotated[object, RealSet.open(0, oo)] = 5.0,
        training_target: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        extension_time: Annotated[object, RealSet.open(0, oo)] = 5.0,
        bio_target: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        transition_time: Annotated[object, RealSet.open(0, oo)] = 10.0,
        intensity_target: Annotated[object, RealSet.open(0, oo)] = 1.0,
        implementation_time: Annotated[object, RealSet.open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.available_land = available_land
        self.rice_area = rice_area
        self.population = population
        self.potential = potential
        self.soil_quality = soil_quality
        self.practice = practice
        self.training = training
        self.bio_fraction = bio_fraction
        self.cropping_intensity = cropping_intensity
        self.conversion_time = conversion_time
        self.discard_rate = discard_rate
        self.growth_rate = growth_rate
        self.consumption = consumption
        self.milling_rate = milling_rate
        self.subsidy = subsidy
        self.farmer_inputs = farmer_inputs
        self.research = research
        self.potential_limit = potential_limit
        self.research_time = research_time
        self.regeneration_time = regeneration_time
        self.degradation = degradation
        self.learning_time = learning_time
        self.training_target = training_target
        self.extension_time = extension_time
        self.bio_target = bio_target
        self.transition_time = transition_time
        self.intensity_target = intensity_target
        self.implementation_time = implementation_time


class PartialAdjustmentInteraction(Interaction):
    """Partial adjustment of a quantity towards a target over an adjustment time.

    Economics names it partial adjustment, as of a policy or an investment that closes a gap to its target at a rate.
    The rate is `(goal(ns) - x) / time(ns)` of a state `x` of a target, with optional noise. With a constant goal and
    time and an additive noise of amplitude `sigma`, the state follows the Ornstein-Uhlenbeck process `dx = (goal - x) /
    time dt + sigma dW`, whose stationary variance is `sigma**2 time / 2`. A goal, a time, or a noise function takes the
    namespace of the interaction, whose `target` holds the values of the target, and a number stands for a constant. A
    goal that is a number applies to every component of a vector state.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose state relaxes.

        state:
            The name of the state of the target that relaxes.

        goal:
            A function of the namespace that returns the goal, or a number.

        time:
            A function of the namespace that returns the relaxation time, or a positive number.

        noise:
            A function of the namespace that returns the amplitude of the noise, a number, or `None` for no noise.

    Raises:
        ValidationError:
            The state is not a name, or a function is neither callable nor a number.

    Examples:
        >>> from skcomplex.systems.general.elements import NonnegativeElement
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.economics.resources import PartialAdjustmentInteraction
        >>> relaxation = PartialAdjustmentInteraction('relaxation', target='stock', goal=10.0, time=0.5)
        >>> system = System(elements=[NonnegativeElement('stock')], interactions=[relaxation], until=5.0, dt=0.01)
        >>> trajectory = system.prepare().simulate()
        >>> round(float(trajectory.get_values('stock.x')[-1]), 3)
        10.0
    """

    _law_classes = (RateLaw, NoiseLaw)

    def _get_tags(self) -> Tags:
        """Return the tags of the rate law, with a noise law for a noise."""
        return self._get_variant_tags((RateLaw, NoiseLaw) if self.noise is not None else (RateLaw,))

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        goal: Callable[[SimpleNamespace], object] | float = 0.0,
        time: Callable[[SimpleNamespace], object] | float = 1.0,
        noise: Callable[[SimpleNamespace], object] | float | None = None,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.goal = goal
        self.time = time
        self.noise = noise

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The state is not a name, or a function is neither callable nor a number.
        """
        super()._check()
        self._check_functions()

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the relaxation of the state and its noise as the laws.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        state = getattr(context.target, self.state)
        laws: list[BaseLaw] = [RateLaw(state, self._broadcast(self._get_rate(context), state))]
        if self.noise is not None:
            laws.append(NoiseLaw(state, self._evaluate(self.noise, context)))
        self.laws_ = laws

    @staticmethod
    def _evaluate(value: object, namespace: SimpleNamespace) -> object:
        """Return a number, or the value of a function of the namespace."""
        return value(namespace) if callable(value) else value

    @staticmethod
    def _broadcast(value: object, state: object) -> object:
        """Return a value with one component per component of a vector state, repeating a number."""
        if isinstance(state, FreeModuleElement) and not isinstance(value, FreeModuleElement | list | tuple):
            return vector(SR, [value] * len(state))
        if isinstance(value, list | tuple):
            return vector(SR, value)
        return value

    def _check_functions(self) -> None:
        """Raise an error for a state that is not a name, or a bad function.

        A bad function is neither callable nor a number.
        """
        if not isinstance(self.state, str):
            error_msg = f'The state of {self.label!r} is {self.state!r}. Give the name of a state of the target.'
            raise ValidationError(error_msg)
        if self.noise is not None and not (callable(self.noise) or isinstance(self.noise, int | float)):
            error_msg = f'The noise of {self.label!r} is {self.noise!r}. Give a function of the namespace or a number.'
            raise ValidationError(error_msg)
        for name in ('goal', 'time'):
            value = getattr(self, name)
            if not (callable(value) or isinstance(value, int | float)):
                error_msg = f'The {name} of {self.label!r} is {value!r}. Give a function of the namespace or a number.'
                raise ValidationError(error_msg)

    def _get_goal(self, namespace: SimpleNamespace) -> object:
        """Return the goal, the hook a subclass overrides to derive it from its parameters."""
        return self._evaluate(self.goal, namespace)

    def _get_time(self, namespace: SimpleNamespace) -> object:
        """Return the relaxation time.

        This is the hook a subclass overrides to derive it from its parameters.
        """
        return self._evaluate(self.time, namespace)

    def _get_rate(self, namespace: SimpleNamespace) -> object:
        """Return the relaxation `(goal - x) / time` of the state.

        Args:
            namespace:
                The namespace of the symbols the rate can use.

        Returns:
            rate:
                The rate of the state.
        """
        state = getattr(namespace.target, self.state)
        goal = self._broadcast(self._get_goal(namespace), state)
        return (goal - state) / self._get_time(namespace)


def _get_productivity(s: SimpleNamespace) -> Expression:
    """Return the productivity of the rice land."""
    return s.potential * series(_get_input_ratio(s), *INPUT_EFFECT) * s.soil_quality * s.practice


def _get_production(s: SimpleNamespace) -> Expression:
    """Return the production of milled rice."""
    return s.milling_rate * _get_productivity(s) * s.rice_area * s.cropping_intensity


def _get_requirement(s: SimpleNamespace) -> Expression:
    """Return the rice the population requires."""
    return s.consumption * TONNES_PER_KG * s.population


def _get_self_sufficiency(s: SimpleNamespace) -> Expression:
    """Return the self-sufficiency, the production over the requirement."""
    return _get_production(s) / _get_requirement(s)


OBSERVABLES = tuple(
    [
        Observable(name, expression, element='rice')
        for name, expression in (
            ('input_ratio', _get_input_ratio),
            ('productivity', _get_productivity),
            ('production', _get_production),
            ('requirement', _get_requirement),
            ('self_sufficiency', _get_self_sufficiency),
        )
    ],
)


class FoodSecuritySystem(BaseSystem):
    """A food security system, the rice self-sufficiency of a country.

    The country acts by subsidy, research, and extension. The land suitable for rice is developed into rice area over
    eight years, and the rice area is discarded for housing, roads, and industry at a small fraction per year. The
    production is the milled share of the productivity times the area times the cropping intensity. The productivity is
    the potential yield, which research raises towards a limit, times a table of the input ratio, the soil quality,
    which chemical fertiliser degrades and fallow regenerates, and the farming practice, which training and extension
    improve through a learning table. The input ratio is the share of the recommended fertiliser that the farmers apply,
    which the subsidy raises, and a target share of bio-fertiliser replaces the chemical one without degrading the soil.
    The requirement is the per capita consumption of a population growing exponentially, and the self-sufficiency level
    is the production over the requirement. Land is conserved, so the rice area peaks once the suitable land is
    developed and then declines, and without research and extension the self-sufficiency falls as the population grows.
    The structure and the initial values follow the food security system of Malaysia of Bala, Arshad and Noh (2017,
    Chapter 10), and the table functions and the rates are illustrative, with the land in millions of hectares, the
    population in millions, the productivity in tonnes of paddy per hectare, the rice in millions of tonnes, and time in
    years.

    The system has the land stocks `rice.available_land` and `rice.rice_area`, the population `rice.population`, the
    factors `rice.potential`, `rice.soil_quality`, `rice.practice`, `rice.training`, `rice.bio_fraction`, and
    `rice.cropping_intensity`, and the flows `rice.development`, `rice.discard`, and `rice.population_growth` per year,
    over years. The observables of the system are `rice.input_ratio`, `rice.productivity`, `rice.production`,
    `rice.requirement`, and `rice.self_sufficiency`.

    Args:
        subsidy:
            The share of the recommended fertiliser that the subsidy pays for.

        bio_target:
            The target share of bio-fertiliser in the inputs.

        research:
            The funding of research for high-yielding varieties, relative to its normal level.

        training_target:
            The target coverage of the farmers by training and extension, from 0 to 1.

        intensity_target:
            The target cropping intensity, the crops per year on the rice area.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        solver:
            The solver of the problem, or `'auto'` for the one the system chooses.

        backend:
            The backend that evaluates the compiled functions, or `'auto'` for the one the system chooses.

    References:
        - Bala et al. 2017

    Examples:
        >>> from skcomplex.systems.economics.resources import FoodSecuritySystem
        >>> FoodSecuritySystem(subsidy=0.0).prepare().system_.elements[0].subsidy
        0.0
    """

    _topics = ('food security', 'agriculture', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        subsidy: float = 0.67,
        bio_target: float = 0.0,
        research: float = 0.0,
        training_target: float = 0.0,
        intensity_target: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 50.0,
        dt: float | None = 0.25,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        backend: BaseBackend | str = 'auto',
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            backend=backend,
        )
        self.subsidy = subsidy
        self.bio_target = bio_target
        self.research = research
        self.training_target = training_target
        self.intensity_target = intensity_target

    @staticmethod
    def _get_rice_laws(namespace: SimpleNamespace) -> list[BaseLaw]:
        """Return the yield potential, the soil, and the practice of the sector."""
        s = namespace.target
        chemical = 1 - s.bio_fraction
        return [
            RateLaw(s.potential, s.research * (s.potential_limit - s.potential) / s.research_time),
            RateLaw(
                s.soil_quality,
                (1 - s.soil_quality) / s.regeneration_time
                - s.degradation * chemical * _get_input_ratio(s) * s.cropping_intensity * s.soil_quality,
            ),
            RateLaw(s.practice, series(s.training, *LEARNING_EFFECT) * (1 - s.practice) / s.learning_time),
        ]

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        sector = RiceSectorElement(
            'rice',
            subsidy=self.subsidy,
            bio_target=self.bio_target,
            research=self.research,
            training_target=self.training_target,
            intensity_target=self.intensity_target,
        )
        transfers = [
            Interaction('sector', roles={'target': 'rice'}, laws=self._get_rice_laws),
            Interaction(
                'land_use',
                roles={'target': 'rice'},
                laws=lambda s: [
                    RateLaw(
                        {s.target.available_land: -1, s.target.rice_area: +1},
                        s.target.available_land / s.target.conversion_time,
                        label='development',
                    ),
                    RateLaw({s.target.rice_area: -1}, s.target.discard_rate * s.target.rice_area, label='discard'),
                ],
            ),
            Interaction(
                'births',
                roles={'target': 'rice'},
                laws=lambda s: [
                    RateLaw(
                        {s.target.population: +1},
                        s.target.growth_rate * s.target.population,
                        label='population_growth',
                    ),
                ],
            ),
        ]
        relaxations = [
            PartialAdjustmentInteraction(
                'training',
                target='rice',
                state='training',
                goal=lambda s: s.target.training_target,
                time=lambda s: s.target.extension_time,
            ),
            PartialAdjustmentInteraction(
                'bio_fraction',
                target='rice',
                state='bio_fraction',
                goal=lambda s: s.target.bio_target,
                time=lambda s: s.target.transition_time,
            ),
            PartialAdjustmentInteraction(
                'cropping_intensity',
                target='rice',
                state='cropping_intensity',
                goal=lambda s: s.target.intensity_target,
                time=lambda s: s.target.implementation_time,
            ),
        ]
        self.system_ = System(self.label, elements=[sector], interactions=[*transfers, *relaxations])
