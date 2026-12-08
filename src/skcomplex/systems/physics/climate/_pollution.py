"""Population and pollution.

The births, deaths, food, and quality of life of a population suffer from its pollution.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.laws.utils import series
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations

ABSORPTION_TIME = ((0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0), (0.6, 2.5, 5.0, 8.0, 11.5, 15.5, 20.0))
BIRTHS_FROM_FOOD = ((0.0, 1.0, 2.0, 3.0, 4.0), (0.0, 1.0, 1.6, 1.9, 2.0))
BIRTHS_FROM_POLLUTION = ((0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0), (1.02, 0.9, 0.7, 0.4, 0.25, 0.15, 0.1))
DEATHS_FROM_FOOD = ((0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0), (30.0, 3.0, 2.0, 1.4, 1.0, 0.7, 0.6, 0.5, 0.5))
DEATHS_FROM_POLLUTION = ((0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0), (0.92, 1.3, 3.3, 4.8, 6.8, 9.2, 9.5))
FOOD_FROM_POLLUTION = ((0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0), (1.02, 0.9, 0.65, 0.35, 0.2, 0.1, 0.05))
CROPPING_INTENSITY = ((0.0, 10.0, 20.0, 30.0, 40.0, 50.0), (1.75, 1.8, 1.9, 2.0, 2.3, 2.5))
LIFE_FROM_FOOD = ((0.0, 1.0, 2.0, 3.0, 4.0), (0.0, 1.0, 1.8, 2.4, 2.7))
LIFE_FROM_POLLUTION = ((0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0), (1.05, 0.85, 0.6, 0.3, 0.15, 0.05, 0.02))


def _get_food_per_capita(s: SimpleNamespace) -> Expression:
    """Return the food per capita, from the stocks of the region and the parameters of the equations."""
    return _get_food(s.region, s.equations, s.t)


def _get_quality_of_life(s: SimpleNamespace) -> Expression:
    """Return the quality of life.

    It is the product of the table multipliers of the food and the pollution ratios.
    """
    food_ratio = _get_food_per_capita(s) / s.equations.subsistence_food
    ratio = _get_pollution_ratio(s.region, s.equations)
    return series(food_ratio, *LIFE_FROM_FOOD) * series(ratio, *LIFE_FROM_POLLUTION)


def _get_food(region: SimpleNamespace, params: SimpleNamespace, t: Expression) -> Expression:
    """Return the food per capita at a time.

    The food follows from the land, the yield, the cropping intensity, and the pollution.
    """
    ratio = _get_pollution_ratio(region, params)
    intensity = series(t, *CROPPING_INTENSITY)
    food = params.cultivated_land * params.crop_yield * intensity * series(ratio, *FOOD_FROM_POLLUTION)
    return food / region.population


def _get_pollution_ratio(region: SimpleNamespace, params: SimpleNamespace) -> Expression:
    """Return the pollution ratio, the pollution over its standard."""
    return region.pollution / params.pollution_standard


class PopulationPollutionSystem(DynamicalSystem):
    """The pollution model of Bala, Arshad, and Noh.

    A population degrades its environment.

    The population generates pollution at `pollution_normal` per person per year, and the environment absorbs the
    pollution over a time that lengthens from 0.6 to 20 years as the pollution ratio, pollution over its standard, rises
    from 0 to 60. This makes the absorption saturate, so a growing population can drive the pollution up steeply.
    Pollution lowers births, food, and the quality of life, and raises deaths, through table multipliers, while food per
    capita over the subsistence food raises births and lowers deaths. The cropping intensity rises from 1.75 to 2.5
    crops per year over 50 years. The model follows Section 4.11.9 of Bala et al. (2017), with its tables and
    parameters, and time in years. The system has the stocks `region.population` and `region.pollution`, and the
    observables `region.food_per_capita` and `region.quality_of_life`.

    `simulate()` runs to time 50 in frames 0.25 apart by default.

    Args:
        population:
            The initial population.

        pollution:
            The initial pollution.

        pollution_normal:
            The pollution one person generates per year.

        pollution_standard:
            The pollution that the pollution ratio divides by.

        birth_normal:
            The normal birth rate per year.

        death_normal:
            The normal death rate per year.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Bala et al. 2017

    Examples:
        >>> from skcomplex.systems.physics.climate import PopulationPollutionSystem
        >>> system = PopulationPollutionSystem(pollution_normal=0.5).prepare().system_
        >>> system.get_params()['equations__pollution_normal']
        0.5
    """

    _horizon = np.arange(201) * 0.25

    _topics = ('pollution', 'population', 'stocks and flows', 'system dynamics', 'lookup tables', 'ode')

    def __init__(
        self,
        *,
        population: float = 100000000.0,
        pollution: float = 10000000.0,
        pollution_normal: float = 0.25,
        pollution_standard: float = 15000000.0,
        birth_normal: float = 0.04,
        death_normal: float = 0.028,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('region.food_per_capita', _get_food_per_capita),
            Observable('region.quality_of_life', _get_quality_of_life),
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
            element='region',
            label=label,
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
        self.population = population
        self.pollution = pollution
        self.pollution_normal = pollution_normal
        self.pollution_standard = pollution_standard
        self.birth_normal = birth_normal
        self.death_normal = death_normal

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'population': self.population,
            'pollution': self.pollution,
        }

    def _get_allowed(self) -> dict[str, object]:
        """Return the allowed values of the stocks."""
        return {
            'population': RealSet.closed_open(0, oo),
            'pollution': RealSet.closed_open(0, oo),
        }

    def _check(self) -> None:
        """Raise an error for a negative rate or a standard that is not positive.

        Raises:
            ValidationError:
                The pollution per person or a normal rate is negative, or the pollution standard is not positive.
        """
        super()._check()
        rates = {
            'pollution_normal': self.pollution_normal,
            'birth_normal': self.birth_normal,
            'death_normal': self.death_normal,
        }
        for name, value in rates.items():
            if value < 0:
                error_msg = f'PopulationPollutionSystem {self.label!r}: {name} must not be negative, not {value!r}.'
                raise ValidationError(error_msg)
        if not self.pollution_standard > 0:
            error_msg = (
                f'PopulationPollutionSystem {self.label!r}: the pollution standard must be positive, not '
                f'{self.pollution_standard!r}.'
            )
            raise ValidationError(error_msg)

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'pollution_normal': self.pollution_normal,
            'pollution_standard': self.pollution_standard,
            'birth_normal': self.birth_normal,
            'death_normal': self.death_normal,
            'subsistence_food': 180.0,
            'cultivated_land': 7.4e6,
            'crop_yield': 2200.0,
        }

    def _get_equations(self) -> Equations:
        """Return the flows of the population and the pollution."""
        return {'population': self._get_population_rate, 'pollution': self._get_pollution_rate}

    @staticmethod
    def _get_population_rate(s: SimpleNamespace) -> Expression:
        """Return the births minus the deaths of the population."""
        region = s.target
        ratio = _get_pollution_ratio(region, s)
        food_ratio = _get_food(region, s, s.t) / s.subsistence_food
        births = s.birth_normal * series(food_ratio, *BIRTHS_FROM_FOOD) * series(ratio, *BIRTHS_FROM_POLLUTION)
        deaths = s.death_normal * series(food_ratio, *DEATHS_FROM_FOOD) * series(ratio, *DEATHS_FROM_POLLUTION)
        return region.population * (births - deaths)

    @staticmethod
    def _get_pollution_rate(s: SimpleNamespace) -> Expression:
        """Return the generation minus the absorption of the pollution."""
        region = s.target
        absorption = region.pollution / series(_get_pollution_ratio(region, s), *ABSORPTION_TIME)
        return s.pollution_normal * region.population - absorption
