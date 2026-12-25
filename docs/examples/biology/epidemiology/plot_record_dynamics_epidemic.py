"""
# Record-dynamics epidemic

A yearly strain infects every resident whose resistance is below its strength, and survivors of an infection are immune
for good. An outbreak needs a strain stronger than every earlier one, a record, so outbreaks come ever more rarely, at
a constant rate in the logarithm of time.
"""

# %%
# The example builds `RecordDynamicsEpidemicSystem` with 2000 residents and runs it for 300 years. The observer saves
# every other year with the default blueprint, whose primary view is the time series of the strength of the strain.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import draw, where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state


class PathogenElement(Element):
    """Pathogen whose strength `StrainDrawInteraction` draws anew every season.

    Args:
        label:
            The label of the pathogen.

        eta:
            The strength of the strain of the current season.
    """

    def __init__(
        self,
        label: str,
        *,
        eta: Annotated[object, RealSet.closed_open(0, 1)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.eta = eta


class StrainDrawInteraction(Interaction):
    """Draw of the strength of the strain of every season, uniform from zero to one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the pathogen.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the strength of the next season, a uniform draw.

        Args:
            context:
                The namespace of the pathogen.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target.eta, update=draw('eta', 'uniform'))]


class ResidentElement(Element):
    """Resident of a population with a fixed resistance to a disease.

    The resident is immune for good once infected.

    Args:
        label:
            The label of the resident or of the group of residents.

        R:
            The resistance, between 0 and 1, where 1 is immunity.

        infected:
            Whether the resident was infected in the last outbreak.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        R: Annotated[float | Array, RealSet.closed(0, 1)] = 0.5,
        infected: Annotated[float | Array, FiniteEnumeratedSet([0, 1])] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.R = R
        self.infected = infected


class ResistanceInfectionInteraction(Interaction):
    """Infection of every resident whose resistance is below the strain strength.

    The strain is the one of the season, and an infected resident becomes immune.

    A resident with `R < eta` is infected in the season and its resistance becomes 1, so it is never infected again.

    Args:
        label:
            The label of the interaction.

        residents:
            The path of the group of residents.

        pathogen:
            The path of the pathogen.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        residents: Role,
        pathogen: Role,
    ) -> None:
        super().__init__(label)
        self.residents = residents
        self.pathogen = pathogen

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the infection and the immunity of the residents whose resistance is below the strength of the strain.

        Args:
            context:
                The namespace of the residents and the pathogen.
        """
        super()._prepare(context)
        resident, strength = context.residents, context.pathogen.eta
        susceptible = strength > resident.R
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=resident.R, update=where(susceptible, 1, resident.R)),
            DynamicLaw(target=resident.infected, update=where(susceptible, 1, 0)),
        ]


class RecordDynamicsEpidemicSystem(BaseSystem):
    """Yearly strains that infect every resident less resistant than their strength.

    The infected residents become immune.

    Every resident keeps a resistance `R` drawn uniformly from `[0, 1]`. Once a year a strain of strength `eta`, drawn
    uniformly from `[0, 1)`, infects the residents with `R < eta`, whose resistance becomes 1. In a large population an
    outbreak happens only in a year whose strain is stronger than every earlier one, a record, so outbreaks thin out as
    time goes on: the mean number of outbreaks in `t` years is close to the harmonic number `H_t`, about `ln t + 0.577`,
    a Poisson process in the logarithm of time. The system has the resistances `residents.R`, the infections of the last
    year `residents.infected`, and the strength `pathogen.eta` of the strain of the coming year.

    Args:
        n_residents:
            The number of residents.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the resistances.

        observables:
            The observables recorded at every frame.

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
        - Jensen 2023
    """

    _topics = ('record dynamics', 'intermittency', 'immunity', 'stochastic map')

    def __init__(
        self,
        *,
        n_residents: int = 10000,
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
        self.n_residents = n_residents

    def _build_system(self) -> System:
        """Return the system of yearly strains that infect less resistant residents."""
        resistance = check_random_state(self.random_state).random(self.n_residents)
        residents = ResidentElement('residents', R=resistance, n_members=self.n_residents)
        return System(
            self.label,
            elements=[residents, PathogenElement('pathogen')],
            interactions=[
                StrainDrawInteraction('strain', target='pathogen'),
                ResistanceInfectionInteraction('infection', residents='residents', pathogen='pathogen'),
            ],
        )


SYSTEM = 'record_dynamics_epidemic'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = (
    RecordDynamicsEpidemicSystem(n_residents=2000, random_state=0).prepare().simulate(observers=[observer], horizon=300)
)

# %%
# Outbreaks in logarithmic time
# -----------------------------
# The mean number of records among `t` draws is the harmonic number `H_t`, about `ln t + 0.577`. The cumulative number
# of outbreaks, averaged over runs, should follow it.

years = np.arange(1, 301)
counts = []
for seed in range(20):
    run = RecordDynamicsEpidemicSystem(n_residents=2000, random_state=seed).prepare().simulate(horizon=300)
    counts.append(np.cumsum(run.get_values('residents.infected').sum(axis=1)[1:] > 0))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(years, np.mean(counts, axis=0), label='mean of 20 runs')
ax.plot(years, np.cumsum(1 / years) - 1 / years, '--', color='black', label='harmonic number of the strains drawn')
ax.set_xscale('log')
ax.set_xlabel('year')
ax.set_ylabel('cumulative outbreaks')
ax.set_title('Outbreaks follow the records of the strain strength')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the mean number of outbreaks in 100 years is the harmonic
# number of the 99 strains drawn, and infected residents become immune.

check_system(RecordDynamicsEpidemicSystem(n_residents=2000, random_state=0))
counts = []
for run_seed in range(30):
    run = (
        RecordDynamicsEpidemicSystem(n_residents=2000, random_state=run_seed)
        .prepare()
        .system_.set_params(random_state=run_seed)
        .prepare()
        .simulate(horizon=100)
    )
    counts.append((run.get_values('residents.infected').sum(axis=1) > 0).sum())
assert abs(np.mean(counts) - sum(1 / k for k in range(1, 100))) < 0.6

run = RecordDynamicsEpidemicSystem(n_residents=500, random_state=3).prepare().simulate(horizon=200)
infected, resistance = run.get_values('residents.infected'), run.get_values('residents.R')
assert np.all(resistance[infected == 1] == 1.0)
assert np.all(infected.sum(axis=0) <= 1)
