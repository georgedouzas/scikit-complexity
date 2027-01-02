"""
# Population and pollution

A growing population pollutes its environment, and the environment absorbs pollution ever more slowly as it
accumulates. Pollution then lowers births, food, and the quality of life, and raises deaths.
"""

# %%
# The run follows the pollution model of Bala et al. over 50 years, from a population of 100 million and a pollution
# of 10 million units. The default blueprint shows the stocks and the observables.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.dynamics import DynamicalSystem, EquationInteraction, ReactionDiffusionSystem
from shared.general.dynamics.types import Equations
from skcomplex.components.laws.utils import series
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.types import Observable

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
    """Return the food per capita, from the stocks of the region and the constants of the equations."""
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
    constants, and time in years. The system has the stocks `region.population` and `region.pollution`, and the
    observables `region.food_per_capita` and `region.quality_of_life`.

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
    """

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

    def _get_constants(self) -> dict[str, object]:
        """Return the value of every constant by name."""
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
        label, names = self._get_element_label(), tuple(self._get_constants())

        def get_params(s: SimpleNamespace) -> SimpleNamespace:
            return SimpleNamespace(**{name: s.get_value(name) for name in names})

        return {
            'population': lambda s: self._get_population_rate(s.get_value(label), get_params(s), s.get_value('time')),
            'pollution': lambda s: self._get_pollution_rate(s.get_value(label), get_params(s)),
        }

    @staticmethod
    def _get_population_rate(region: SimpleNamespace, params: SimpleNamespace, t: Expression) -> Expression:
        """Return the births minus the deaths of the population."""
        ratio = _get_pollution_ratio(region, params)
        food_ratio = _get_food(region, params, t) / params.subsistence_food
        births = params.birth_normal * series(food_ratio, *BIRTHS_FROM_FOOD) * series(ratio, *BIRTHS_FROM_POLLUTION)
        deaths = params.death_normal * series(food_ratio, *DEATHS_FROM_FOOD) * series(ratio, *DEATHS_FROM_POLLUTION)
        return region.population * (births - deaths)

    @staticmethod
    def _get_pollution_rate(region: SimpleNamespace, params: SimpleNamespace) -> Expression:
        """Return the generation minus the absorption of the pollution."""
        absorption = region.pollution / series(_get_pollution_ratio(region, params), *ABSORPTION_TIME)
        return params.pollution_normal * region.population - absorption


SYSTEM = 'population_pollution'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = PopulationPollutionSystem().prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.25)

# %%
# The four curves of Bala et al.
# ------------------------------
# As in Fig. 4.33 of Bala et al. (2017), the pollution should climb towards 90 million, the population double, the food
# per capita fall towards the subsistence level of 180, and the quality of life fall below 1.

times = np.asarray(trajectory.times)
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
for ax, name in zip(axes.ravel(), ['pollution', 'population', 'food_per_capita', 'quality_of_life'], strict=True):
    ax.plot(times, np.ravel(trajectory.get_values(f'region.{name}')))
    ax.set_title(name.replace('_', ' '))
for ax in axes[1]:
    ax.set_xlabel('years')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, it follows the published run of Bala et al. and absorbs
# its pollution without emissions. The checks of `ReactionDiffusionSystem` of `shared.general.dynamics` follow.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


check_system(PopulationPollutionSystem())
published = PopulationPollutionSystem().prepare().simulate(horizon=np.arange(201) * 0.25)
pollution, population, food = _series(published, 'region.pollution', 'region.population', 'region.food_per_capita')
assert np.all(np.diff(pollution) > 0)
assert math.isclose(pollution[-1], 9e7, rel_tol=0.1)
assert math.isclose(population[-1], 2.1e8, rel_tol=0.1)
assert food[0] > 280
assert math.isclose(food[-1], 180.0, rel_tol=0.05)
clean = PopulationPollutionSystem(pollution_normal=0.0, pollution=5e7).prepare().simulate(horizon=20.0)
pollution = _series(clean, 'region.pollution')[0]
assert np.all(np.diff(pollution) < 0)
assert pollution[-1] < 1e6


class ReactionDiffusionDecaySystem(ReactionDiffusionSystem):
    """A field that decays through a reaction it returns as an interaction, with its own boundary."""

    def _get_boundaries(self) -> Mapping[str, object]:
        return {'u': 'zero-flux'}

    def _get_equation_interactions(self) -> list[EquationInteraction]:
        return [EquationInteraction('decay', target='medium', equations={'u': lambda s: -s.get_value('medium.u')})]


def front_position(values: np.ndarray, spacing: float) -> float:
    """Return the position where the front crosses one half."""
    return float(np.argmax(values < 0.5)) * spacing


def test_reaction_diffusion_front_moves_at_the_fisher_speed() -> None:
    """Test that the Fisher-Kolmogorov front moves at a speed within 5 percent of `2 sqrt(r D)`."""
    spacing, r, D = 0.25, 1.0, 1.0
    initial = np.zeros(800)
    initial[:20] = 1.0
    system = ReactionDiffusionSystem(
        states={'u': initial},
        equations={'u': lambda s: s.get_value('r') * s.get_value('medium.u') * (1 - s.get_value('medium.u'))},
        diffusivities={'u': D},
        shape=800,
        spacing=spacing,
        boundary='reflecting',
        constants={'r': r},
    )
    trajectory = system.prepare().simulate(horizon=_horizon(80, 20))
    values = trajectory.get_values('medium.u')
    speed = (front_position(values[4], spacing) - front_position(values[2], spacing)) / 40.0
    assert np.allclose(speed, 2 * np.sqrt(r * D), rtol=0.05, atol=0)


def test_reaction_diffusion_field_without_diffusivity_changes_site_by_site() -> None:
    """Test that a field with kinetics and no diffusivity decays on every site on its own."""
    system = ReactionDiffusionSystem(
        states={'u': np.array([1.0, 0.0, 2.0, 0.0]), 'w': 0.0},
        equations={'u': lambda s: -s.get_value('medium.u')},
        diffusivities={'w': 1.0},
        shape=4,
    )
    values = system.prepare().simulate(horizon=np.arange(2.0)).get_values('medium.u')
    np.testing.assert_allclose(values[-1], np.array([1.0, 0.0, 2.0, 0.0]) * np.exp(-1.0), rtol=1e-5)


def test_reaction_diffusion_takes_boundaries_per_field_and_its_own_kinetics() -> None:
    """Test that a subclass gives the boundary of a field and its kinetics as interactions."""
    system = ReactionDiffusionDecaySystem(states={'u': 1.0}, diffusivities={'u': 1.0}, shape=8)
    system.prepare()
    assert system.system_.components[0].space.boundary == {'u': 'zero-flux'}
    assert [interaction.label for interaction in system.system_.components[1:3]] == ['decay', 'equations']
    values = system.prepare().simulate(horizon=np.arange(2.0)).get_values('medium.u')
    np.testing.assert_allclose(values[-1], np.exp(-1.0), rtol=1e-5)


def test_reaction_diffusion_spectral_diffusion_damps_a_mode() -> None:
    """Test that spectral diffusion damps a sine mode of a periodic line at the rate `D k^2`."""
    size = 32
    k = 2 * np.pi / size
    initial = np.sin(k * np.arange(size))
    system = ReactionDiffusionSystem(
        states={'u': initial},
        diffusivities={'u': 2.0},
        shape=size,
        discretization='spectral',
    )
    values = system.prepare().simulate(horizon=_horizon(10, 10)).get_values('medium.u')
    np.testing.assert_allclose(values[-1], initial * np.exp(-2.0 * k**2 * 10.0), atol=1e-4)


def test_reaction_diffusion_noise_is_stochastic() -> None:
    """Test that a noise amplitude makes the system stochastic."""
    system = ReactionDiffusionSystem(
        states={'u': 0.0},
        equations={'u': lambda s: -s.get_value('medium.u')},
        diffusivities={'u': 1.0},
        noises={'u': 0.1},
        shape=8,
    )
    assert system.prepare().get_tags().system_tags.randomness == 'stochastic'


def test_reaction_diffusion_rejects_the_diffusivity_of_an_unknown_field() -> None:
    """Test that a diffusivity of an undeclared field names it."""
    system = ReactionDiffusionSystem(states={'u': 0.0}, diffusivities={'v': 1.0}, shape=4)
    with expect_error(ValidationError, "'v'"):
        system.prepare()


test_reaction_diffusion_front_moves_at_the_fisher_speed()
test_reaction_diffusion_field_without_diffusivity_changes_site_by_site()
test_reaction_diffusion_takes_boundaries_per_field_and_its_own_kinetics()
test_reaction_diffusion_spectral_diffusion_damps_a_mode()
test_reaction_diffusion_noise_is_stochastic()
test_reaction_diffusion_rejects_the_diffusivity_of_an_unknown_field()
