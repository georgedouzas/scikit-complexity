"""Differentiable agents of a COVID-19 epidemic in households, schools, and companies, after Quera-Bofarull et al."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import scipy.sparse
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import draw, reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state

BINARY = FiniteEnumeratedSet([0, 1])
HOUSEHOLD_ADULTS = 2
HOUSEHOLD_CHILDREN = 2


class CovidAgentElement(Element):
    """Agent of the differentiable COVID-19 model, susceptible, infected, or recovered.

    Args:
        label:
            The label of the agent or the group.

        s:
            1 for a susceptible agent.

        i:
            1 for an infected agent.

        r:
            1 for a recovered agent.

        new:
            1 for an agent infected in the last step.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import CovidAgentElement
        >>> CovidAgentElement('agent', i=1).i
        1
    """

    def __init__(
        self,
        label: str,
        *,
        s: Annotated[float | Array, BINARY] = 1,
        i: Annotated[float | Array, BINARY] = 0,
        r: Annotated[float | Array, BINARY] = 0,
        new: Annotated[float | Array, BINARY] = 0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.s = s
        self.i = i
        self.r = r
        self.new = new


class CaseCountElement(Element):
    """Daily infections of children and of adults, counted the step after they happen.

    Args:
        label:
            The label of the element.

        children:
            The children infected in the step before.

        adults:
            The adults infected in the step before.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import CaseCountElement
        >>> CaseCountElement('cases').children
        0.0
    """

    def __init__(
        self,
        label: str,
        *,
        children: float = 0.0,
        adults: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.children = children
        self.adults = adults


class CovidTransmissionInteraction(Interaction):
    """Infection and recovery of agents by relaxed Bernoulli draws, Eq. 6 of Quera-Bofarull et al. (2023).

    A susceptible agent is infected with the probability `1 - exp(-psi sum_L beta_L I_L)`, where `I_L` is the share of
    infected agents among the other members of its place of kind `L`, household, school, or company, read through a
    weighted sum with the weights `1 / (n_L - 1)` of co-members. An infected agent recovers with the probability
    `gamma`. Both are Bernoulli draws with a temperature, which every backend but JAX draws exactly, and JAX relaxes so
    runs have gradients in the transmissions. The interaction declares its draws reparameterized.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of agents.

        contacts:
            The weights of the co-members of every agent at its places, one matrix per kind of place.

        temperature:
            The temperature of the relaxed draws on JAX.

        hard:
            Whether JAX runs draw exact agents with the gradients of the relaxation.

        beta_household:
            The transmission of households.

        beta_school:
            The transmission of schools.

        beta_company:
            The transmission of companies.

        psi:
            The susceptibility of every agent.

        gamma:
            The probability per day that an infected agent recovers.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.biology.epidemiology import CovidTransmissionInteraction
        >>> CovidTransmissionInteraction('spread', target='people', contacts=(np.eye(2),), temperature=0.1).temperature
        0.1
    """

    _law_classes = (UpdateLaw,)
    _draws = True
    _reparameterized = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        contacts: tuple[scipy.sparse.csr_array | npt.NDArray[np.float64], ...],
        temperature: float = 0.1,
        hard: bool = False,
        beta_household: Annotated[float, RealSet.closed_open(0, oo)] = 0.9,
        beta_school: Annotated[float, RealSet.closed_open(0, oo)] = 0.6,
        beta_company: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        psi: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0,
        gamma: Annotated[float, RealSet.closed(0, 1)] = 0.2,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.contacts = contacts
        self.temperature = temperature
        self.hard = hard
        self.beta_household = beta_household
        self.beta_school = beta_school
        self.beta_company = beta_company
        self.psi = psi
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the updates of the states of every agent.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        namespace = context
        s = namespace.target
        betas = (namespace.beta_household, namespace.beta_school, namespace.beta_company)
        pressure = sum(
            beta * reduction(s.other.i, weights=weights) for beta, weights in zip(betas, self.contacts, strict=True)
        )
        infected = draw(
            'infect',
            'bernoulli',
            p=1 - exp(-namespace.psi * pressure),
            temperature=self.temperature,
            hard=self.hard,
        )
        recovered = draw('recover', 'bernoulli', p=namespace.gamma, temperature=self.temperature, hard=self.hard)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(s.s, s.s - s.s * infected),
            UpdateLaw(s.i, s.i + s.s * infected - s.i * recovered),
            UpdateLaw(s.r, s.r + s.i * recovered),
            UpdateLaw(s.new, s.s * infected),
        ]


class CaseCountInteraction(Interaction):
    """Count of the agents infected in the last step, among children and among adults.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the counts.

        source:
            The path of the group of agents.

        children:
            1 for every agent that is a child, 0 for an adult.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.biology.epidemiology import CaseCountInteraction
        >>> CaseCountInteraction('count', target='cases', source='people', children=np.ones(2)).source
        'people'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        source: Role,
        children: npt.NDArray[np.float64],
    ) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.children = children

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the counts of the new infections of children and of adults.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        namespace = context
        cases, people = namespace.target, namespace.source
        children = np.asarray(self.children, dtype=float)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(cases.children, reduction(people.new, over=people, weights=children)),
            UpdateLaw(cases.adults, reduction(people.new, over=people, weights=1.0 - children)),
        ]


class DifferentiableCovidAbmSystem(BaseSystem):
    """Differentiable agents of a COVID-19 epidemic, after Quera-Bofarull et al. (2023).

    The model of Quera-Bofarull et al. (2023, arXiv 2305.15340), a small version of GradABM-JUNE: a seeded synthetic
    population of households of two adults and two children, where children go to schools and adults to companies.
    Agents are susceptible, infected, or recovered, and are infected and recover by the relaxed Bernoulli draws of
    `CovidTransmissionInteraction`, Eq. 6, with a transmission `beta_L` per kind of place. NumPy runs draw exact agents
    and JAX runs relax the draws, so the system holds the tag `differentiable` and variational calibration fits the
    three transmissions through its JAX run. Time runs in days. The system has the group `people`, the element `cases`
    with the infections of children and adults of the day before, and the observable `daily_infections`.

    `simulate()` runs to time 30 by default, in frames at the default spacing of its form.

    Args:
        n_households:
            The number of households.

        n_schools:
            The number of schools.

        n_companies:
            The number of companies.

        beta_household:
            The transmission of households.

        beta_school:
            The transmission of schools.

        beta_company:
            The transmission of companies.

        gamma:
            The probability per day that an infected agent recovers.

        initial_infected:
            The number of agents infected at the start.

        temperature:
            The temperature of the relaxed draws on JAX.

        hard:
            Whether JAX runs draw exact agents with the gradients of the relaxation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the population and of the initial infections.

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
        - Quera-Bofarull et al. 2023
        - Aylett-Bullock et al. 2021
        - Chopra et al. 2023

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import DifferentiableCovidAbmSystem
        >>> DifferentiableCovidAbmSystem(n_households=10, random_state=0).get_tags().system_tags.differentiable
        True
    """

    _horizon = 30

    _topics = ('agents', 'covid-19', 'differentiable', 'calibration', 'households')

    def __init__(
        self,
        *,
        n_households: int = 100,
        n_schools: int = 4,
        n_companies: int = 10,
        beta_household: float = 0.9,
        beta_school: float = 0.6,
        beta_company: float = 0.3,
        gamma: float = 0.2,
        initial_infected: int = 10,
        temperature: float = 0.1,
        hard: bool = False,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('daily_infections', group='people', variable='new', kind='sum'),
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
        self.n_households = n_households
        self.n_schools = n_schools
        self.n_companies = n_companies
        self.beta_household = beta_household
        self.beta_school = beta_school
        self.beta_company = beta_company
        self.gamma = gamma
        self.initial_infected = initial_infected
        self.temperature = temperature
        self.hard = hard

    @staticmethod
    def _get_contacts(places: npt.NDArray[np.intp]) -> scipy.sparse.csr_array:
        """Return the weights `1 / (n - 1)` of the other members of the place of every agent, 0 for no place."""
        members = places >= 0
        same = (places[:, None] == places[None, :]) & members[:, None] & members[None, :]
        np.fill_diagonal(same, False)
        sizes = same.sum(axis=1, keepdims=True)
        return scipy.sparse.csr_array(np.where(same, 1.0 / np.maximum(sizes, 1), 0.0))

    def _build_system(self) -> System:
        """Return the agents of the synthetic population with their places and the case counts."""
        rng = check_random_state(self.random_state)
        size = HOUSEHOLD_ADULTS + HOUSEHOLD_CHILDREN
        n_agents = self.n_households * size
        children = np.tile(np.arange(size) >= HOUSEHOLD_ADULTS, self.n_households)
        households = np.repeat(np.arange(self.n_households), size)
        schools = np.where(children, rng.integers(self.n_schools, size=n_agents), -1)
        companies = np.where(children, -1, rng.integers(self.n_companies, size=n_agents))
        infected = np.zeros(n_agents)
        infected[rng.choice(n_agents, size=self.initial_infected, replace=False)] = 1.0
        people = CovidAgentElement(
            'people',
            s=1.0 - infected,
            i=infected,
            n_members=n_agents,
        )
        contacts = tuple(self._get_contacts(places) for places in (households, schools, companies))
        spread = CovidTransmissionInteraction(
            'spread',
            target='people',
            contacts=contacts,
            temperature=self.temperature,
            hard=self.hard,
            beta_household=self.beta_household,
            beta_school=self.beta_school,
            beta_company=self.beta_company,
            gamma=self.gamma,
        )
        count = CaseCountInteraction('count', target='cases', source='people', children=children.astype(float))
        return System(self.label, elements=[people, CaseCountElement('cases')], interactions=[spread, count])
