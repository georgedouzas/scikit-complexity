"""Epidemiology systems: outbreaks by record dynamics.

An outbreak strikes only when a strain beats every earlier one.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role, check_random_state


class PathogenElement(Element):
    """Pathogen whose strength `StrainDrawInteraction` draws anew every season.

    Args:
        label:
            The label of the pathogen.

        eta:
            The strength of the strain of the current season.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import PathogenElement
        >>> PathogenElement('pathogen').eta
        0.0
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

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import StrainDrawInteraction
        >>> StrainDrawInteraction('strain', target='pathogen').target
        'pathogen'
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
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target.eta, draw('eta', 'uniform'))]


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

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ResidentElement
        >>> ResidentElement('resident', R=0.3).R
        0.3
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

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import ResistanceInfectionInteraction
        >>> ResistanceInfectionInteraction('infection', residents='people', pathogen='flu').pathogen
        'flu'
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
        self.laws_: list[BaseLaw] = [
            UpdateLaw(resident.R, where(susceptible, 1, resident.R)),
            UpdateLaw(resident.infected, where(susceptible, 1, 0)),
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

    `simulate()` runs to time 1000 in frames 1 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import RecordDynamicsEpidemicSystem
        >>> RecordDynamicsEpidemicSystem(n_residents=100, random_state=0).prepare().system_.elements[0].n_members
        100
    """

    _horizon = np.arange(1001.0)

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
