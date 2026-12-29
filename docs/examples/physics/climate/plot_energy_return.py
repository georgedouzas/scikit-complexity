"""
# Declining energy return

A society extracts a finite energy reserve and reinvests part of the net energy in more extraction. As the reserve
depletes, the energy return on investment falls, so the net energy peaks before the gross extraction, and the net
energy per person, with a population that keeps growing, peaks earlier still.
"""

# %%
# The reserve holds 1000 energy units with an initial return of 20 to 1, a tenth of the net energy is reinvested, and
# the population grows by 1.5 percent a year. The run lasts 250 years. The blueprint shows the extraction capacity
# and the reserve.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime import ConservationObserver
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Quantity


def _get_gross_energy(sector: SimpleNamespace, params: SimpleNamespace) -> Expression:
    """Return the gross energy extracted per year, from the stocks of the sector and the constants of the flows."""
    return sector.capacity * sector.reserve / params.reserve_size


def _get_extraction_cost(sector: SimpleNamespace, params: SimpleNamespace) -> Expression:
    """Return the energy the extraction work costs per year."""
    return _get_gross_energy(sector, params) / _get_eroi(sector, params)


def _get_eroi(sector: SimpleNamespace, params: SimpleNamespace) -> Expression:
    """Return the energy return on investment.

    It falls with the remaining fraction of the reserve.
    """
    return 1 + (params.initial_eroi - 1) * (sector.reserve / params.reserve_size) ** params.decline


def _get_system_eroi(s: SimpleNamespace) -> Expression:
    """Return the energy return on investment of the energy sector of the system."""
    return _get_eroi(s.energy, s.flows)


def _get_system_gross_energy(s: SimpleNamespace) -> Expression:
    """Return the gross energy the energy sector of the system extracts per year."""
    return _get_gross_energy(s.energy, s.flows)


def _get_system_extraction_cost(s: SimpleNamespace) -> Expression:
    """Return the energy the extraction work of the system costs per year."""
    return _get_extraction_cost(s.energy, s.flows)


class EnergySectorElement(Element):
    """Energy sector of a society.

    The sector holds a finite reserve, the capacity that extracts it, and the population it supplies.

    The capacity draws the gross energy `capacity reserve / reserve_size` from the reserve. Part of it pays for the
    extraction work, the gross energy divided by the energy return on investment
    `1 + (initial_eroi - 1) (reserve / reserve_size)^decline`, and the rest is the net energy society receives. A share
    `reinvestment` of the net energy builds capacity, which depreciates over `lifetime`, and the population grows at
    the rate `birth_rate - death_rate`. The flows of `EnergyReturnSystem` hold these constants.

    Args:
        label:
            The label of the sector.

        reserve:
            The initial energy reserve.

        capacity:
            The initial extraction capacity, the gross energy per year from a full reserve.

        population:
            The initial population.
    """

    def __init__(
        self,
        label: str,
        *,
        reserve: Annotated[float, RealSet.closed_open(0, oo), Quantity('energy')] = 1000.0,
        capacity: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        population: Annotated[float, RealSet.closed_open(0, oo), Quantity('people')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.reserve = reserve
        self.capacity = capacity
        self.population = population


def _get_net_per_capita(s: SimpleNamespace) -> Expression:
    """Return the net energy per person of the energy sector of the system."""
    return (_get_gross_energy(s.energy, s.flows) - _get_extraction_cost(s.energy, s.flows)) / s.energy.population


class EnergyReturnSystem(BaseSystem):
    """The extraction of a finite energy reserve.

    Its energy return on investment declines as it depletes.

    The extraction capacity draws the gross energy from the reserve at a rate that falls with the remaining fraction,
    since the easy sources go first. Part of the gross energy pays for the extraction work, the gross energy divided by
    the energy return on investment (EROI), which falls from `initial_eroi` to one with the cube of the remaining
    fraction as the reserve empties. The rest is the net energy that society receives. Society reinvests a share of the
    net energy in extraction capacity, which depreciates, and the population grows exponentially with no feedback from
    the energy it receives. Energy is conserved, every unit leaving the reserve is either cost or net energy, so the
    gross energy rises exponentially and peaks, the net energy peaks before it, and the net energy per person peaks
    earlier still. The structure follows Mobus (2022, Section 9.6) and its figures of peak net energy, with illustrative
    constants in energy units, persons, and years. The system has the reserve `energy.reserve`, the capacity
    `energy.capacity`, the population `energy.population`, and the flows `energy.energy_cost`, `energy.net_energy`,
    `energy.births`, and `energy.deaths` per year, over years. The observables of the system are `energy.eroi`,
    `energy.gross_energy`, `energy.extraction_cost`, and `energy.net_per_capita`.

    Args:
        reserve:
            The initial energy reserve, also its full size.

        capacity:
            The initial extraction capacity, the gross energy per year from a full reserve.

        initial_eroi:
            The energy return on investment of a full reserve.

        decline:
            The power of the remaining fraction of the reserve in the energy return on investment.

        reinvestment:
            The share of the net energy reinvested in extraction capacity.

        lifetime:
            The lifetime of the extraction capacity in years.

        birth_rate:
            The relative birth rate of the population per year.

        death_rate:
            The relative death rate of the population per year.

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
        - Mobus 2022
    """

    _topics = ('energy', 'net energy', 'stocks and flows', 'system dynamics', 'ode')

    def __init__(
        self,
        *,
        reserve: float = 1000.0,
        capacity: float = 0.1,
        initial_eroi: float = 20.0,
        decline: float = 3.0,
        reinvestment: float = 0.1,
        lifetime: float = 20.0,
        birth_rate: float = 0.03,
        death_rate: float = 0.015,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('energy.eroi', _get_system_eroi),
            Observable('energy.gross_energy', _get_system_gross_energy),
            Observable('energy.extraction_cost', _get_system_extraction_cost),
            Observable('energy.net_per_capita', _get_net_per_capita),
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
        self.reserve = reserve
        self.capacity = capacity
        self.initial_eroi = initial_eroi
        self.decline = decline
        self.reinvestment = reinvestment
        self.lifetime = lifetime
        self.birth_rate = birth_rate
        self.death_rate = death_rate

    def _check(self) -> None:
        """Raise an error for a constant outside its range.

        Raises:
            ValidationError:
                The reserve, the return on investment, the decline, or the lifetime is not positive, or the death rate
                is negative.
        """
        super()._check()
        positive = {
            'reserve': self.reserve,
            'initial_eroi': self.initial_eroi,
            'decline': self.decline,
            'lifetime': self.lifetime,
        }
        for name, value in positive.items():
            if not value > 0:
                error_msg = f'EnergyReturnSystem {self.label!r}: {name} must be positive, not {value!r}.'
                raise ValidationError(error_msg)
        if self.death_rate < 0:
            error_msg = f'EnergyReturnSystem {self.label!r}: death_rate must not be negative, not {self.death_rate!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _get_sector_laws(s: SimpleNamespace) -> list[DynamicLaw]:
        """Return the extraction of the reserve and its energy cost.

        The laws also hold the growth of the capacity and the population.

        Args:
            s:
                The view of the flows, which reads the energy sector `energy` and the constants of the flows.

        Returns:
            laws:
                The flows out of the reserve, the rate law of the capacity, and the births and deaths.
        """
        sector = s.get_value('energy')
        names = ('reserve_size', 'initial_eroi', 'decline', 'reinvestment', 'lifetime', 'birth_rate', 'death_rate')
        params = SimpleNamespace(**{name: s.get_value(name) for name in names})
        cost = _get_extraction_cost(sector, params)
        net = _get_gross_energy(sector, params) - cost
        return [
            DynamicLaw(target={sector.reserve: -1}, rate=cost, label='energy_cost'),
            DynamicLaw(target={sector.reserve: -1}, rate=net, label='net_energy'),
            DynamicLaw(target=sector.capacity, rate=params.reinvestment * net - sector.capacity / params.lifetime),
            DynamicLaw(target={sector.population: +1}, rate=params.birth_rate * sector.population, label='births'),
            DynamicLaw(target={sector.population: -1}, rate=params.death_rate * sector.population, label='deaths'),
        ]

    def _build_system(self) -> System:
        """Return the system of the energy sector and its finite reserve."""
        sector = EnergySectorElement('energy', reserve=self.reserve, capacity=self.capacity)
        params = {
            'reserve_size': self.reserve,
            'initial_eroi': self.initial_eroi,
            'decline': self.decline,
            'reinvestment': self.reinvestment,
            'lifetime': self.lifetime,
            'birth_rate': self.birth_rate,
            'death_rate': self.death_rate,
        }
        flows = Interaction(
            'flows',
            constants=params,
            laws=EnergyReturnSystem._get_sector_laws,
        )
        return System(self.label, components=[sector, flows])


SYSTEM = 'energy_return'

# Every view shows the whole run, not the default window that follows the latest frame.
whole_run = rrb.TimeAxis(
    view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
)
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/energy/capacity', name='extraction capacity', axis_x=whole_run),
        rrb.TimeSeriesView(origin='/energy/reserve', name='reserve', axis_x=whole_run),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = EnergyReturnSystem(random_state=0).prepare().simulate(observers=[observer], horizon=np.arange(251.0))

# %%
# Three peaks
# -----------
# Every unit leaving the reserve is either extraction cost or net energy, so the cost and the net energy add up to
# the gross energy at every year. The cost share is the inverse of the energy return, which grows as the reserve
# empties, so the net energy should peak a few years before the gross energy and fall faster. Dividing by a growing
# population moves the peak of the net energy per person about fifteen years earlier.

times = np.asarray(trajectory.times)
series = {
    'gross energy': trajectory.get_values('energy.gross_energy'),
    'net energy': trajectory.get_values('energy.net_energy'),
    'extraction cost': trajectory.get_values('energy.energy_cost'),
}
fig, (flows, per_capita) = plt.subplots(1, 2, figsize=(10, 4))
for name, values in series.items():
    peak = times[np.argmax(values)]
    flows.plot(times, values, label=f'{name}, peak at year {peak:.0f}')
flows.set_xlabel('years')
flows.set_ylabel('energy per year')
flows.set_title('Gross energy, its cost, and the net energy')
flows.legend(fontsize=8)
net_per_capita = trajectory.get_values('energy.net_per_capita')
per_capita.plot(times, net_per_capita, label=f'peak at year {times[np.argmax(net_per_capita)]:.0f}')
per_capita.set_xlabel('years')
per_capita.set_ylabel('net energy per person per year')
per_capita.set_title('Net energy per person')
per_capita.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the net energy per person peaks before the net energy,
# which peaks before the gross energy, and the rates are constants of the flows.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _peak(trajectory, name):
    """Return the time at which a recorded series peaks."""
    return float(np.asarray(trajectory.times)[np.argmax(trajectory.get_values(name))])


check_system(EnergyReturnSystem(random_state=0))
components = EnergyReturnSystem().prepare().system_.set_params(observables=list(EnergyReturnSystem().observables))
monitored = components.prepare().simulate(_horizon(250, 1.0), observers=[ConservationObserver()])
gross = _peak(monitored, 'energy.gross_energy')
net = _peak(monitored, 'energy.net_energy')
per_capita = _peak(monitored, 'energy.net_per_capita')
assert per_capita < net < gross
np.testing.assert_allclose(
    monitored.get_values('energy.energy_cost') + monitored.get_values('energy.net_energy'),
    monitored.get_values('energy.gross_energy'),
)
assert monitored.get_values('energy.eroi')[-1] < monitored.get_values('energy.eroi')[0] / 2
built = EnergyReturnSystem(reinvestment=0.2, birth_rate=0.02).prepare().system_
params = built.get_params()
assert (params['flows__reinvestment'], params['flows__birth_rate']) == (0.2, 0.02)
assert 'energy__reinvestment' not in params
idle = (
    built.set_params(flows__reinvestment=0.0).prepare().simulate(horizon=np.arange(11.0)).get_values('energy.capacity')
)
assert np.all(np.diff(idle) < 0)
