"""
# Hilsa fishery

Hilsa spawn in the rivers, grow in the ocean for two years, and return to spawn. The fishery catches the juveniles
leaving the rivers and the adults about to spawn. Under the present catch the population settles where the spawning
grounds fill, a lower catch of juveniles raises the stock, and a heavier catch of spawners drives it to collapse.
"""

# %%
# The run starts from 375 million spawners and lasts ten years, in months. The blueprint shows the millions of adults
# about to spawn and of juveniles in the rivers.

import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import minimum
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity

TONNES_PER_MILLION_KG = 1e3
FEMALE_FRACTION = 0.5
MAX_NESTS = 60.0
SPAWNING_TIME = 1.0
WEIGHT_PER_ADULT = 0.82
WEIGHT_PER_JUVENILE = 0.09
STAGES = (
    ('eggs', 'hatching_time', 1.0, 'egg_loss', 0.99),
    ('larvae', 'larval_time', 2.0, 'larval_loss', 0.8),
    ('juveniles', 'river_time', 8.0, 'juvenile_loss', 0.4),
    ('yearlings', 'ocean_time', 12.0, 'first_year_loss', 0.3),
    ('adults', 'adult_ocean_time', 12.0, 'second_year_loss', 0.5),
    ('migrants', 'migration_time', 2.0, 'migration_loss', 0.25),
)
STAGE_NAMES = (*(stage for stage, *_ in STAGES), 'spawners')


class HilsaElement(Element):
    """Life cycle of the hilsa, with one stock of fish per stage.

    It holds the fish of every stage. The stages of `HilsaFisherySystem` hold their durations and the shares of their
    losses and catch, the egg deposition and the spawning the constants of the spawning, and the weighing the
    weights of the fish, which the observables read.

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
    ) -> None:
        super().__init__(label)
        self.eggs = eggs
        self.larvae = larvae
        self.juveniles = juveniles
        self.yearlings = yearlings
        self.adults = adults
        self.migrants = migrants
        self.spawners = spawners


def _nests(s: SimpleNamespace) -> Expression:
    """Return the nests of the spawners, limited by the spawning grounds."""
    return minimum(s.female_fraction * _get_spawning(s), s.max_nests)


def _get_adult_weight(s: SimpleNamespace) -> Expression:
    """Return the weight of the adults about to spawn, in tonnes."""
    return s.weight_per_adult * s.spawners * TONNES_PER_MILLION_KG


def _get_juvenile_weight(s: SimpleNamespace) -> Expression:
    """Return the weight of the juveniles, in tonnes."""
    return s.weight_per_juvenile * s.juveniles * TONNES_PER_MILLION_KG


def _observe(function: Callable[[SimpleNamespace], Expression], s: SimpleNamespace) -> Expression:
    """Return a function of the stages of the hilsa and of the constants of the deposition, spawning, and weights."""
    return function(
        SimpleNamespace(**vars(s.egg_deposition), **vars(s.spawning), **vars(s.weighing), **vars(s.hilsa)),
    )


OBSERVABLES = (
    Observable('hilsa.nests', partial(_observe, _nests)),
    Observable('hilsa.adult_weight', partial(_observe, _get_adult_weight)),
    Observable('hilsa.juvenile_weight', partial(_observe, _get_juvenile_weight)),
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

        A share goes to each loss and the rest to the next stage. The stage holds its duration `time` and the share of
        every loss under their names, and reports the flow to the next stage as `hilsa.<label>` and the flow to every
        loss as `hilsa.<label>_<loss>`.
        """
        shares = [share for share, _, _ in losses]

        def drain(s: SimpleNamespace) -> list[DynamicLaw]:
            """Return the flow into the next stage and the flow to every loss."""
            held = s.get_value(f'hilsa.{stock}')
            flows: list[DynamicLaw] = [
                DynamicLaw(
                    target={held: -1, s.get_value(f'hilsa.{following}'): +1},
                    rate=HilsaFisherySystem._get_survival(s, stock, time, shares),
                    label=label,
                ),
            ]
            flows += [
                DynamicLaw(
                    target={held: -1},
                    rate=HilsaFisherySystem._get_loss(s, stock, time, share),
                    label=f'{label}_{sink}',
                )
                for share, _, sink in losses
            ]
            return flows

        durations = {name: duration for _, name, duration, _, _ in STAGES}
        params = {time: durations[time], **{share: value for share, value, _ in losses}}
        return Interaction(label, constants=params, laws=drain)

    @staticmethod
    def _get_outflow(s: SimpleNamespace, stock: str, time: str) -> Expression:
        """Return the outflow of a stage over the duration it holds."""
        return s.get_value(f'hilsa.{stock}') / s.get_value(time)

    @staticmethod
    def _get_survival(s: SimpleNamespace, stock: str, time: str, shares: list[str]) -> Expression:
        """Return the outflow of a stage that survives its losses into the next stage."""
        return (1 - sum((s.get_value(share) for share in shares), start=0)) * HilsaFisherySystem._get_outflow(
            s,
            stock,
            time,
        )

    @staticmethod
    def _get_loss(s: SimpleNamespace, stock: str, time: str, share: str) -> Expression:
        """Return the outflow of a stage to one loss."""
        return s.get_value(share) * HilsaFisherySystem._get_outflow(s, stock, time)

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
        self.spawners = spawners
        self.eggs_per_nest = eggs_per_nest
        self.juvenile_harvest = juvenile_harvest
        self.adult_harvest = adult_harvest
        self.migration_loss = migration_loss

    def _get_birth_death(self) -> list[Interaction]:
        """Return the life cycle flows of the stages of the hilsa.

        They are the spawning, hatching, growth, migration, losses, and catch. The spawning holds the adult harvest and
        the spawning time, which the egg deposition reads as `s.get_value('spawning.<name>')`.
        """
        mortality = 'mortality'
        shares = {name: share for _, _, _, name, share in STAGES}
        return [
            Interaction(
                'egg_deposition',
                constants={
                    'eggs_per_nest': self.eggs_per_nest,
                    'female_fraction': FEMALE_FRACTION,
                    'max_nests': MAX_NESTS,
                },
                laws=lambda s: [
                    DynamicLaw(
                        target={s.get_value('hilsa.eggs'): +1},
                        rate=s.get_value('eggs_per_nest')
                        * _nests(HilsaFisherySystem._get_hilsa(s, ('female_fraction', 'max_nests'), 'spawning.')),
                        label='egg_deposition',
                    ),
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
                constants={'adult_harvest': self.adult_harvest, 'spawning_time': SPAWNING_TIME},
                laws=lambda s: [
                    DynamicLaw(
                        target={s.get_value('hilsa.spawners'): -1},
                        rate=_get_spawning(HilsaFisherySystem._get_hilsa(s)),
                        label='spawning',
                    ),
                    DynamicLaw(
                        target={s.get_value('hilsa.spawners'): -1},
                        rate=s.get_value('adult_harvest')
                        * s.get_value('hilsa.spawners')
                        / s.get_value('spawning_time'),
                        label='adult_catch',
                    ),
                ],
            ),
            Interaction(
                'weighing',
                constants={'weight_per_adult': WEIGHT_PER_ADULT, 'weight_per_juvenile': WEIGHT_PER_JUVENILE},
            ),
        ]

    @staticmethod
    def _get_hilsa(s: SimpleNamespace, constants: Sequence[str] = (), spawning: str = '') -> SimpleNamespace:
        """Return the stages of the hilsa, with the constants of an interaction and those of the spawning.

        The constants of the spawning are read at the prefix `spawning` of their paths, such as `'spawning.'`.
        """
        values = {name: s.get_value(name) for name in constants}
        values |= {name: s.get_value(f'{spawning}{name}') for name in ('adult_harvest', 'spawning_time')}
        return SimpleNamespace(**values, **{name: s.get_value(f'hilsa.{name}') for name in STAGE_NAMES})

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

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        hilsa = HilsaElement('hilsa')
        hilsa.set_params(
            **self._get_filled_stages(
                self.spawners,
                self.eggs_per_nest,
                self.juvenile_harvest,
                self.adult_harvest,
                self.migration_loss,
            ),
        )
        return System(self.label, components=[hilsa, *self._get_birth_death()])


SYSTEM = 'hilsa_fishery'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/hilsa/spawners', name='adults about to spawn', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/hilsa/juveniles', name='juveniles', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = HilsaFisherySystem().prepare().simulate(horizon=np.arange(241) * 0.5, observers=[observer])

# %%
# Management scenarios
# --------------------
# Each spawner replaces itself about 1.26 times at the present catch, so the stock grows until the nests are full and
# then holds. Catching fewer juveniles lets more of the same eggs reach maturity and should raise the stock and the
# catch of adults. Catching 90 percent of the spawners pushes the replacement below one, and the stock should decay
# year after year.

fig, (stock, catch) = plt.subplots(1, 2, figsize=(10, 4))
scenarios = {
    'present catch': {},
    'juvenile catch 0.2': {'juvenile_harvest': 0.2},
    'adult catch 0.9': {'adult_harvest': 0.9},
}
for name, changes in scenarios.items():
    scenario = (
        trajectory if not changes else HilsaFisherySystem(**changes).prepare().simulate(horizon=np.arange(241) * 0.5)
    )
    times = np.asarray(scenario.times) / 12
    stock.plot(times, scenario.get_values('hilsa.adult_weight'), label=name)
    catch.plot(times, scenario.get_values('hilsa.adult_catch') * 0.82e3, label=name)
stock.set_xlabel('years')
stock.set_ylabel('tonnes')
stock.set_title('Weight of adults about to spawn')
stock.set_yscale('log')
stock.legend()
catch.set_xlabel('years')
catch.set_ylabel('tonnes per month')
catch.set_title('Catch of adults')
catch.set_yscale('log')
catch.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, the stock settles, gains from a lower juvenile catch, and collapses under a
# heavy adult catch, and the stages and the weighing hold their shares, durations, and weights.

check_system(HilsaFisherySystem())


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


def _run_monitored(system, dt, until, observed=None):
    """Return the trajectory of a system under a conservation monitor, with the observables of `observed`."""
    observables = [] if observed is None else list(observed.observables)
    configured = _configured(system, observables=observables)
    return configured.prepare().simulate(_horizon(until, dt), observers=[ConservationObserver()])


base = _run_monitored(HilsaFisherySystem().prepare().system_, 0.5, 240).get_values('hilsa.spawners')
assert np.ptp(base[-24:]) < 1e-3 * base[-1]
protected = _run_monitored(HilsaFisherySystem(juvenile_harvest=0.2).prepare().system_, 0.5, 240).get_values(
    'hilsa.spawners',
)
assert protected[-1] > 2 * base[-1]
overfished = _run_monitored(HilsaFisherySystem(adult_harvest=0.9).prepare().system_, 0.5, 240).get_values(
    'hilsa.spawners',
)
assert overfished[-1] < 0.1 * overfished[0]

params = HilsaFisherySystem(juvenile_harvest=0.3, eggs_per_nest=1e5).prepare().system_.get_params()
assert (params['young_entering_ocean__juvenile_harvest'], params['egg_deposition__eggs_per_nest']) == (0.3, 1e5)
assert (params['hatching__egg_loss'], params['adults_leaving__migration_loss']) == (0.99, 0.25)
assert 'hilsa__juvenile_harvest' not in params

built = HilsaFisherySystem().prepare().system_
params = built.get_params()
assert (params['hatching__hatching_time'], params['weighing__weight_per_adult']) == (1.0, 0.82)
weight = _run_monitored(built, 0.5, 1, HilsaFisherySystem()).get_values('hilsa.adult_weight')[0]
built.set_params(weighing__weight_per_adult=1.64).prepare()
heavier = _run_monitored(built, 0.5, 1, HilsaFisherySystem()).get_values('hilsa.adult_weight')[0]
assert math.isclose(heavier, 2 * weight, rel_tol=1e-6)

built = HilsaFisherySystem().prepare().system_
params = built.get_params()
assert params['spawning__adult_harvest'] == 0.8
assert 'egg_deposition__adult_harvest' not in params
eggs = _run_monitored(built, 0.5, 1, HilsaFisherySystem()).get_values('hilsa.eggs')
spared = _run_monitored(built.set_params(spawning__adult_harvest=0.99), 0.5, 1, HilsaFisherySystem())
assert spared.get_values('hilsa.eggs')[-1] - eggs[0] < eggs[-1] - eggs[0]
