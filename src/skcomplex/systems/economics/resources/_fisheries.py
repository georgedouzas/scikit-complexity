"""Fishery systems: the life cycle of a migratory fish through stages.

Natural losses and the catch deplete the stages.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import minimum
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Quantity

TONNES_PER_MILLION_KG = 1e3
FEMALE_FRACTION = 0.5
MAX_NESTS = 60.0
SPAWNING_TIME = 1.0
STAGES = (
    ('eggs', 'hatching_time', 1.0, 'egg_loss', 0.99),
    ('larvae', 'larval_time', 2.0, 'larval_loss', 0.8),
    ('juveniles', 'river_time', 8.0, 'juvenile_loss', 0.4),
    ('yearlings', 'ocean_time', 12.0, 'first_year_loss', 0.3),
    ('adults', 'adult_ocean_time', 12.0, 'second_year_loss', 0.5),
    ('migrants', 'migration_time', 2.0, 'migration_loss', 0.25),
)


class HilsaElement(Element):
    """Life cycle of the hilsa, with one stock of fish per stage.

    It holds the durations of the stages and the parameters of the spawning, which the observables read. The stages of
    `HilsaFisherySystem` hold the shares of their losses and catch, and the egg deposition the eggs per nest.

    Args:
        label:
            The label of the element.

        eggs:
            The eggs in the nests, in millions of fish.

        larvae:
            The larvae in the rivers, in millions of fish.

        juveniles:
            The juveniles in the rivers, in millions of fish.

        yearlings:
            The fish in their first year in the ocean, in millions of fish.

        adults:
            The fish in their second year in the ocean, in millions of fish.

        migrants:
            The adults migrating back to the rivers, in millions of fish.

        spawners:
            The adults about to spawn, in millions of fish.

        female_fraction:
            The fraction of the spawners that are female and build a nest.

        max_nests:
            The most nests the spawning grounds hold.

        spawning_time:
            The duration of the spawning, in months.

        hatching_time:
            The time the eggs take to hatch, in months.

        larval_time:
            The time the larvae take to become juveniles, in months.

        river_time:
            The time the juveniles stay in the rivers, in months.

        ocean_time:
            The time the fish spend in their first year in the ocean, in months.

        adult_ocean_time:
            The time the fish spend in their second year in the ocean, in months.

        migration_time:
            The time the migration back to the rivers takes, in months.

        adult_harvest:
            The fraction of the adults about to spawn that the fishery catches.

        weight_per_adult:
            The weight of an adult, in kilograms.

        weight_per_juvenile:
            The weight of a juvenile, in kilograms.
    """

    def __init__(
        self,
        label: str,
        *,
        eggs: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 0.0,
        larvae: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 0.0,
        juveniles: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 0.0,
        yearlings: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 0.0,
        adults: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 0.0,
        migrants: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 0.0,
        spawners: Annotated[float, RealSet.closed_open(0, oo), Quantity('fish')] = 375.0,
        female_fraction: Annotated[float, RealSet.closed_open(0, oo)] = FEMALE_FRACTION,
        max_nests: Annotated[float, RealSet.closed_open(0, oo)] = MAX_NESTS,
        spawning_time: Annotated[float, RealSet.open(0, oo)] = SPAWNING_TIME,
        hatching_time: Annotated[float, RealSet.open(0, oo)] = 1.0,
        larval_time: Annotated[float, RealSet.open(0, oo)] = 2.0,
        river_time: Annotated[float, RealSet.open(0, oo)] = 8.0,
        ocean_time: Annotated[float, RealSet.open(0, oo)] = 12.0,
        adult_ocean_time: Annotated[float, RealSet.open(0, oo)] = 12.0,
        migration_time: Annotated[float, RealSet.open(0, oo)] = 2.0,
        adult_harvest: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        weight_per_adult: Annotated[float, RealSet.closed_open(0, oo)] = 0.82,
        weight_per_juvenile: Annotated[float, RealSet.closed_open(0, oo)] = 0.09,
    ) -> None:
        super().__init__(label)
        self.eggs = eggs
        self.larvae = larvae
        self.juveniles = juveniles
        self.yearlings = yearlings
        self.adults = adults
        self.migrants = migrants
        self.spawners = spawners
        self.female_fraction = female_fraction
        self.max_nests = max_nests
        self.spawning_time = spawning_time
        self.hatching_time = hatching_time
        self.larval_time = larval_time
        self.river_time = river_time
        self.ocean_time = ocean_time
        self.adult_ocean_time = adult_ocean_time
        self.migration_time = migration_time
        self.adult_harvest = adult_harvest
        self.weight_per_adult = weight_per_adult
        self.weight_per_juvenile = weight_per_juvenile


def _nests(s: SimpleNamespace) -> Expression:
    """Return the nests of the spawners, limited by the spawning grounds."""
    return minimum(s.female_fraction * _get_spawning(s), s.max_nests)


def _get_adult_weight(s: SimpleNamespace) -> Expression:
    """Return the weight of the adults about to spawn, in tonnes."""
    return s.weight_per_adult * s.spawners * TONNES_PER_MILLION_KG


def _get_juvenile_weight(s: SimpleNamespace) -> Expression:
    """Return the weight of the juveniles, in tonnes."""
    return s.weight_per_juvenile * s.juveniles * TONNES_PER_MILLION_KG


OBSERVABLES = (
    Observable('nests', _nests, element='hilsa'),
    Observable('adult_weight', _get_adult_weight, element='hilsa'),
    Observable('juvenile_weight', _get_juvenile_weight, element='hilsa'),
)


def _get_spawning(s: SimpleNamespace) -> Expression:
    """Return the spawning.

    It is the adults about to spawn that the catch spares over the spawning time.
    """
    return (1 - s.adult_harvest) * s.spawners / s.spawning_time


class HilsaFisherySystem(BaseSystem):
    """A hilsa fishery, the life cycle of a migratory fish.

    The catch of juveniles and spawners depletes it. Spawning adults lay eggs in nests in the rivers, and the number of
    nests is limited by the spawning grounds. The eggs hatch into larvae within a month, the larvae become juveniles
    within two months, and the juveniles stay in the rivers for eight months before they enter the ocean. The fish
    mature in the ocean over two years, migrate back to the rivers, and spawn. Every stage drains over its duration, and
    a fixed fraction of its outflow is lost to natural mortality, to the catch of juveniles, or to the catch of spawning
    adults, while the rest enters the next stage. Fish are conserved, every change of a stage is a flow, and the
    population settles where the spawning grounds fill, unless the catch keeps the reproduction below replacement. The
    stages, the durations, and the loss fractions follow the hilsa system of Bala, Arshad and Noh (2017, Chapter 9),
    with the stocks in millions of fish and time in months.

    The system has the stages `hilsa.eggs`, `hilsa.larvae`, `hilsa.juveniles`, `hilsa.yearlings`, `hilsa.adults`,
    `hilsa.migrants`, and `hilsa.spawners`, and the flows between the stages, among them `hilsa.egg_deposition`,
    `hilsa.young_entering_ocean_catch`, and `hilsa.adult_catch`, per month, over months. The observables of the system
    are the nests `hilsa.nests`, and the weights `hilsa.adult_weight` and `hilsa.juvenile_weight` in tonnes.

    Args:
        spawners:
            The initial number of adults about to spawn.

        eggs_per_nest:
            The number of eggs per nest.

        juvenile_harvest:
            The fraction of the juveniles leaving the rivers that the fishery catches.

        adult_harvest:
            The fraction of the adults about to spawn that the fishery catches.

        migration_loss:
            The fraction of the adults lost during their migration to the rivers.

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
        >>> from skcomplex.systems.economics.resources import HilsaFisherySystem
        >>> HilsaFisherySystem(adult_harvest=0.5).prepare().system_.elements[0].adult_harvest
        0.5
    """

    _topics = ('fishery', 'life cycle', 'stocks and flows', 'system dynamics', 'ode')

    @staticmethod
    def _get_stage(
        label: str,
        stock: str,
        following: str,
        time: str,
        losses: tuple[tuple[str, float, str], ...],
    ) -> Interaction:
        """Return the flows that drain a stage over its duration.

        A share goes to each loss and the rest to the next stage. The stage reads the duration `time` of the hilsa by
        name and holds the share of every loss under its name, and reports the flow to the next stage as
        `hilsa.<label>` and the flow to every loss as `hilsa.<label>_<loss>`.
        """
        shares = [share for share, _, _ in losses]

        def drain(s: SimpleNamespace) -> list[BaseLaw]:
            """Return the flow into the next stage and the flow to every loss."""
            held = getattr(s.target, stock)
            flows: list[BaseLaw] = [
                RateLaw(
                    {held: -1, getattr(s.target, following): +1},
                    HilsaFisherySystem._get_survival(s, stock, time, shares),
                    label=label,
                ),
            ]
            flows += [
                RateLaw({held: -1}, HilsaFisherySystem._get_loss(s, stock, time, share), label=f'{label}_{sink}')
                for share, _, sink in losses
            ]
            return flows

        params = {share: value for share, value, _ in losses}
        return Interaction(label, roles={'target': 'hilsa'}, params=params, laws=drain)

    @staticmethod
    def _get_outflow(s: SimpleNamespace, stock: str, time: str) -> Expression:
        """Return the outflow of a stage over its duration."""
        return getattr(s.target, stock) / getattr(s.target, time)

    @staticmethod
    def _get_survival(s: SimpleNamespace, stock: str, time: str, shares: list[str]) -> Expression:
        """Return the outflow of a stage that survives its losses into the next stage."""
        return (1 - sum((getattr(s, share) for share in shares), start=0)) * HilsaFisherySystem._get_outflow(
            s,
            stock,
            time,
        )

    @staticmethod
    def _get_loss(s: SimpleNamespace, stock: str, time: str, share: str) -> Expression:
        """Return the outflow of a stage to one loss."""
        return getattr(s, share) * HilsaFisherySystem._get_outflow(s, stock, time)

    def __init__(
        self,
        *,
        spawners: float = 375.0,
        eggs_per_nest: float = 2e5,
        juvenile_harvest: float = 0.48,
        adult_harvest: float = 0.8,
        migration_loss: float = 0.25,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 120.0,
        dt: float | None = 0.5,
        observables: Sequence[Observable] = OBSERVABLES,
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.spawners = spawners
        self.eggs_per_nest = eggs_per_nest
        self.juvenile_harvest = juvenile_harvest
        self.adult_harvest = adult_harvest
        self.migration_loss = migration_loss

    def _get_birth_death(self) -> list[Interaction]:
        """Return the life cycle flows of the stages of the hilsa.

        They are the spawning, hatching, growth, migration, losses, and catch.
        """
        mortality = 'mortality'
        shares = {name: share for _, _, _, name, share in STAGES}
        return [
            Interaction(
                'egg_deposition',
                roles={'target': 'hilsa'},
                params={'eggs_per_nest': self.eggs_per_nest},
                laws=lambda s: [
                    RateLaw({s.target.eggs: +1}, s.eggs_per_nest * _nests(s.target), label='egg_deposition'),
                ],
            ),
            self._get_stage(
                'hatching',
                'eggs',
                'larvae',
                'hatching_time',
                (('egg_loss', shares['egg_loss'], mortality),),
            ),
            self._get_stage(
                'juvenile_entering',
                'larvae',
                'juveniles',
                'larval_time',
                (('larval_loss', shares['larval_loss'], mortality),),
            ),
            self._get_stage(
                'young_entering_ocean',
                'juveniles',
                'yearlings',
                'river_time',
                (
                    ('juvenile_loss', shares['juvenile_loss'], mortality),
                    ('juvenile_harvest', self.juvenile_harvest, 'catch'),
                ),
            ),
            self._get_stage(
                'maturation',
                'yearlings',
                'adults',
                'ocean_time',
                (('first_year_loss', shares['first_year_loss'], mortality),),
            ),
            self._get_stage(
                'adults_entering',
                'adults',
                'migrants',
                'adult_ocean_time',
                (('second_year_loss', shares['second_year_loss'], mortality),),
            ),
            self._get_stage(
                'adults_leaving',
                'migrants',
                'spawners',
                'migration_time',
                (('migration_loss', self.migration_loss, mortality),),
            ),
            Interaction(
                'spawning',
                roles={'target': 'hilsa'},
                laws=lambda s: [
                    RateLaw({s.target.spawners: -1}, _get_spawning(s.target), label='spawning'),
                    RateLaw(
                        {s.target.spawners: -1},
                        s.target.adult_harvest * s.target.spawners / s.target.spawning_time,
                        label='adult_catch',
                    ),
                ],
            ),
        ]

    @staticmethod
    def _get_filled_stages(
        spawners: float,
        eggs_per_nest: float,
        juvenile_harvest: float,
        adult_harvest: float,
        migration_loss: float,
    ) -> dict[str, float]:
        """Return the stages filled by the egg deposition of the initial spawners.

        The deposition fills them through the life cycle.
        """
        spawning = FEMALE_FRACTION * (1 - adult_harvest) * spawners / SPAWNING_TIME
        inflow = eggs_per_nest * min(spawning, MAX_NESTS)
        losses = {'juveniles': STAGES[2][4] + juvenile_harvest, 'migrants': migration_loss}
        stages = {}
        for name, _, duration, _, fraction in STAGES:
            stages[name] = inflow * duration
            inflow *= 1 - losses.get(name, fraction)
        return {**stages, 'spawners': spawners}

    def _prepare(self, context: None = None) -> None:
        """Set the system of the components built from the model parameters."""
        super()._prepare(context)
        hilsa = HilsaElement('hilsa', adult_harvest=self.adult_harvest)
        hilsa.set_params(
            **self._get_filled_stages(
                self.spawners,
                self.eggs_per_nest,
                self.juvenile_harvest,
                self.adult_harvest,
                self.migration_loss,
            ),
        )
        self.system_ = System(self.label, elements=[hilsa], interactions=self._get_birth_death())
