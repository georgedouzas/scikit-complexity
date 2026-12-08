"""Wage systems: Ajani's Choice.

In it, employers learn to pay migrant workers below the minimum wage.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state


class FarmerView(AgentViewProtocol, Protocol):
    """View of an employer of Ajani's Choice, with its states as attributes."""

    wage: float
    employed: float


class HarvesterView(AgentViewProtocol, Protocol):
    """View of a worker of Ajani's Choice, with its states as attributes."""

    slum: float
    working: float
    pay: float
    total_pay: float


class FarmerElement(Element):
    """Employer of Ajani's Choice.

    It offers a daily wage until the workforce it needs is filled. The working day holds the workforce and the area of
    every employer.

    Args:
        label:
            The label of the employer or the group.

        wage:
            The daily wage the employer offers, the minimum wage being 1.

        employed:
            The number of workers the employer has hired today.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.organizations import FarmerElement
        >>> FarmerElement('farmer', wage=1.5).wage
        1.5
    """

    _visual = ('agents', {'color_by': 'wage', 'color_range': (0.0, 2.0)})

    def __init__(
        self,
        label: str,
        *,
        wage: Annotated[object, RealSet.closed(0, 2)] = 1.0,
        employed: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.wage = wage
        self.employed = employed


class HarvesterElement(Element):
    """Migrant worker of Ajani's Choice.

    It asks the employers near its slum for a day of work.

    Args:
        label:
            The label of the worker or the group.

        slum:
            The slum the worker lives in, 0 or 1.

        working:
            Whether the worker works today.

        pay:
            The pay of the worker today.

        total_pay:
            The pay the worker has earned so far.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.social.organizations import HarvesterElement
        >>> HarvesterElement('worker', slum=1.0).slum
        1.0
    """

    _visual = ('agents', {'color_by': 'pay', 'color_range': (0.0, 2.0)})

    def __init__(
        self,
        label: str,
        *,
        slum: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        working: Annotated[object, FiniteEnumeratedSet([0, 1])] = 0.0,
        pay: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        total_pay: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.slum = slum
        self.working = working
        self.pay = pay
        self.total_pay = total_pay


class HarvestInteraction(Interaction):
    """Working day of Ajani's Choice.

    Hiring happens in the morning, and wage adjustment and chat among employers in the evening. Every worker asks the
    employers of its local area, the area of its slum, and moves to the other slum when its area has none. In each of
    `asks` rounds every worker without work, in random order, asks a random employer it has not asked yet, and an
    employer whose workforce is not filled offers its wage. The worker accepts if the wage is at least the minimum wage
    1, if it did not work yesterday for at least the minimum wage, or if no employer is left to ask. In the evening
    every employer lowers its wage by `adjustment` if it filled its workforce and raises it otherwise, within
    `[0.1, 2]`, and then, in random order, sets its wage to the mean wage of `chat` random employers. The interaction
    reports the number of workers paid below the minimum wage, `slaves`, and of workers paid at least the minimum wage,
    `in_work`.

    Args:
        label:
            The label of the interaction.

        employers:
            The path of the group of employers.

        workers:
            The path of the group of workers.

        asks:
            The number of employers a worker asks for work in a day.

        chat:
            The number of employers whose wages an employer averages in the evening.

        adjustment:
            The change of the wage of an employer after a day.

        workforce:
            The number of workers every employer needs every day.

        area:
            The area of the farm of every employer, 0 near the first slum and 1 near the second.

    Examples:
        >>> from skcomplex.systems.social.organizations import HarvestInteraction
        >>> HarvestInteraction('day', employers='employers', workers='workers').chat
        3
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('slaves', 'in_work')

    def __init__(
        self,
        label: str,
        *,
        employers: Role,
        workers: Role,
        asks: Annotated[int, NN] = 1,
        chat: Annotated[int, NN] = 3,
        adjustment: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        workforce: Annotated[npt.ArrayLike, PerMember('employers'), NN] = 50.0,
        area: Annotated[npt.ArrayLike, PerMember('employers'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(label)
        self.employers = employers
        self.workers = workers
        self.asks = asks
        self.chat = chat
        self.adjustment = adjustment
        self.workforce = workforce
        self.area = area

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the rule of the working day.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._work)]

    def _hire(self, farmers: list[FarmerView], harvesters: list[HarvesterView], system: SystemView) -> None:
        """Let the workers ask the employers of their area for work.

        The workers accept or refuse their offers.
        """
        rng = system.random_state
        areas = {
            area: [farmer for farmer in farmers if system.get_parameter('area', farmer) == area] for area in (0.0, 1.0)
        }
        asked: dict[int, list[FarmerView]] = {}
        desperate: dict[int, bool] = {}
        for harvester in harvesters:
            if not areas[harvester.slum]:
                harvester.slum = 1.0 - harvester.slum
            asked[harvester.id] = list(areas[harvester.slum])
            desperate[harvester.id] = not (harvester.working and harvester.pay >= 1)
            harvester.working, harvester.pay = 0.0, 0.0
        for _ in range(int(self.asks)):
            for position in rng.permutation(len(harvesters)).tolist():
                harvester = harvesters[position]
                left = asked[harvester.id]
                if harvester.working or not left:
                    continue
                farmer = left.pop(int(rng.integers(len(left))))
                if farmer.employed >= system.get_parameter('workforce', farmer):
                    continue
                if farmer.wage >= 1 or desperate[harvester.id] or not left:
                    harvester.working, harvester.pay = 1.0, farmer.wage
                    farmer.employed += 1

    def _work(self, system: SystemView) -> None:
        """Run one working day.

        Args:
            system:
                The system.
        """
        farmers = cast(list[FarmerView], system.get_agents(self.employers))
        harvesters = cast(list[HarvesterView], system.get_agents(self.workers))
        rng = system.random_state
        for farmer in farmers:
            farmer.employed = 0.0
        self._hire(farmers, harvesters, system)
        for harvester in harvesters:
            harvester.total_pay += harvester.pay
        for farmer in farmers:
            filled = farmer.employed >= system.get_parameter('workforce', farmer)
            step = -self.adjustment if filled else self.adjustment
            farmer.wage = float(np.clip(farmer.wage + step, 0.1, 2.0))
        chat = min(int(self.chat), len(farmers))
        for position in rng.permutation(len(farmers)).tolist():
            partners = rng.choice(len(farmers), chat, replace=False).tolist()
            farmers[position].wage = float(np.mean([farmers[partner].wage for partner in partners]))
        system.report('slaves', float(sum(item.working and item.pay < 1 for item in harvesters)))
        system.report('in_work', float(sum(item.working and item.pay >= 1 for item in harvesters)))


class AjanisChoiceSystem(BaseSystem):
    """Chesney's Ajani's Choice, migrant farm workers and employers.

    Underpayment emerges among them. Employers need between 50 and 99 workers a day each and start with a random wage
    between 1 and 2, the minimum wage being 1. Workers live in two slums, `n_workers` in each, and ask the employers of
    their local area for work every morning, accepting an offer below the minimum wage only when desperate, after a day
    without work at the minimum wage, or when no employer is left to ask. Every evening employers lower their wage if
    they filled their workforce and raise it otherwise, by `adjustment`, within `[0.1, 2]`, and then average the wages
    of `chat` random employers (Chesney 2021 sections 3.3 and 3.8). A worker paid below the minimum wage is a slave, and
    a run lasts 60 days, two summer months. When workers outnumber the jobs, desperation drags the wages below the
    minimum, as with the default 10 employers and 1000 workers. The NetLogo listing of section 3.8 accepts a low offer
    when yesterday's pay was above the minimum, against rule 3 of the text, and the system follows the text.

    The system has the groups `employers` and `workers`, and the reporters `day.slaves` and `day.in_work`.

    `simulate()` runs to time 60 by default, in frames at the default spacing of its form.

    Args:
        n_employers:
            The number of employers.

        n_workers:
            The number of workers in each slum.

        asks:
            The number of employers a worker asks for work in a day.

        chat:
            The number of employers whose wages an employer averages in the evening.

        adjustment:
            The change of the wage of an employer after a day.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Chesney 2021
        - Chesney, Evans, Gold, and Trautrims 2018

    Examples:
        >>> from skcomplex.systems.social.organizations import AjanisChoiceSystem
        >>> AjanisChoiceSystem(n_employers=5, n_workers=10, random_state=0).prepare().system_.elements[1].n_members
        20
    """

    _horizon = 60

    _topics = ('agents', 'labour exploitation', 'wages', 'emergence')

    def __init__(
        self,
        *,
        n_employers: int = 10,
        n_workers: int = 500,
        asks: int = 1,
        chat: int = 3,
        adjustment: float = 0.2,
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
        self.n_employers = n_employers
        self.n_workers = n_workers
        self.asks = asks
        self.chat = chat
        self.adjustment = adjustment

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        wage = 1.0 + rng.random(self.n_employers)
        workforce = rng.integers(50, 100, size=self.n_employers).astype(float)
        area = rng.integers(2, size=self.n_employers).astype(float)
        employers = FarmerElement('employers', wage=wage, n_members=self.n_employers)
        workers = HarvesterElement('workers', slum=np.repeat([0.0, 1.0], self.n_workers), n_members=2 * self.n_workers)
        day = HarvestInteraction(
            'day',
            employers='employers',
            workers='workers',
            asks=self.asks,
            chat=self.chat,
            adjustment=self.adjustment,
            workforce=workforce,
            area=area,
        )
        return System(self.label, elements=[employers, workers], interactions=[day])
