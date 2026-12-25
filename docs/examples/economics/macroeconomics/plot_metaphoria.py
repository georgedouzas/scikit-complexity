"""
# Metaphoria

A mortal population lives on patches of food that resist harvesting. Hunter-gatherers pool their labour on a patch and
share the harvest, and they have children who inherit, with mutations, their propensities to breed and to explore, so
the propensities evolve under the test of survival. The population neither dies out nor explodes. The view shows the
population of the hunter-gatherers over 250 steps, rising from 100 in a first wave of births and then fluctuating
between about 80 and 150, above the births and the starvations of every step.
"""

# %%
# The example builds `MetaphoriaSystem` with 100 adults on a periodic 20 x 20 lattice of patches whose food capacity is
# drawn up to 15 and whose resistance up to 5. Every adult brings 5 units of labour and eats 2 units of food per step.
# The blueprint shows the observable `population` above the reporters `census.births` and `census.starvations`.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.economics.resources import RegrowthInteraction
from shared.general.matching import MatchingInteraction
from shared.general.matching.types import Match
from skcomplex.analysis import distribution
from skcomplex.components.elements import Element
from skcomplex.components.interactions import BaseInteraction, Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import pairs, transfer
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, Pairing
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Member, Observable, PerMember, Quantity, Role, check_random_state

PROPENSITIES = {'fertility': 0.3, 'exploration': 1.0, 'enterprise': 0.3, 'restlessness': 0.1}
ALIVE, STARVED, AGED = 0.0, 1.0, 2.0
OLD_AGE_DEATH = 1 / 7
ECONOMIES = ('hunter_gatherer', 'monetary')
PHASES = ('growth', 'work', 'banking', 'hiring', 'market', 'living', 'census')
SIGHT = 5.0


@runtime_checkable
class BusinessView(AgentViewProtocol, Protocol):
    """Firm as the rules see it.

    It holds its holdings, stock, wage, price, owner, workforce, and sales.
    """

    money: float
    loans: float
    stock: float
    wage: float
    price: float
    owner: float
    workers: float
    vacancies: float
    revenue: float


class CentralBankView(AgentViewProtocol, Protocol):
    """Bank as its rule sees it: its `money` and its `loans`."""

    money: float
    loans: float


class CentralBankElement(Element):
    """Bank that creates money as loans.

    The transfer `dividends` of the system pays the income to a random person, or to a random firm when nobody lives.

    The money it issued, a negative holding, and the loans it holds sum to zero after every step, so every unit of
    money in the economy is matched by a loan.

    Args:
        label:
            The label of the bank or the group.

        money:
            The money of the bank, the negative of the money it issued plus its income of the step.

        loans:
            The loans the bank holds.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the land.

        n_members:
            The number of banks, or `None` for one.

        space:
            The land the banks live on, whose axes `x` and `y` place them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        money: Annotated[object, Quantity('money')] = 0.0,
        loans: Annotated[object, Quantity('credit')] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.money = money
        self.loans = loans


type Dividends = list[tuple[CentralBankView, SettlerView | BusinessView]]


@runtime_checkable
class PlotView(AgentViewProtocol, Protocol):
    """Patch as the rules see it: its `food`."""

    food: float


class PlotElement(Element):
    """Patch of land whose food grows back by a share of its capacity every step.

    It is harvested against a resistance. The regrowth is a `RegrowthInteraction` of the group of patches, relative to
    the capacity, which holds the capacity of every patch and its share, and the harvest of the people or the firms
    holds the resistance of every patch.

    Args:
        label:
            The label of the patch or the site group.

        food:
            The food on the patch.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the land.

        n_members:
            The number of patches, or `None` for one.

        space:
            The land the patches live on, whose axes `x` and `y` place them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        food: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.food = food


@runtime_checkable
class SettlerView(AgentViewProtocol, Protocol):
    """Person as the rules see it.

    It holds its holdings, age, family, job, fate, and propensities.
    """

    food: float
    money: float
    loans: float
    age: float
    parent: float
    employer: float
    harvested: float
    born: float
    fate: float
    fertility: float
    exploration: float
    enterprise: float
    restlessness: float


class SettlerElement(Element):
    """Mortal person who eats, ages, raises children, and moves.

    In the monetary economy, the person also works and founds firms, by the rule of `LivingInteraction`, which holds
    the needs, ages, and reserves of the people. A fed adult has a child with the probability `fertility`, and the child
    inherits the four propensities, each moved by a normal mutation and kept in [0, 1]. A person that moves goes far
    with the probability `exploration`. In the monetary economy an unemployed adult on a patch with food but no firm
    founds one with the probability `enterprise`, and a worker quits with the probability `restlessness`.

    Args:
        label:
            The label of the person or the group.

        food:
            The food the person holds.

        money:
            The money the person holds.

        loans:
            The loans the person holds, negative for a debt taken over from a firm.

        age:
            The age in steps.

        parent:
            The parent among the people, or -1.

        employer:
            The firm that employs the person among the firms, or -1.

        harvested:
            The food the person harvested or earned in the step.

        born:
            The step of the person's last child.

        fate:
            0 while alive, 1 after starving, and 2 after dying of old age, until the census removes the person.

        fertility:
            The probability of a child in a step.

        exploration:
            The probability of moving far.

        enterprise:
            The probability of founding a firm.

        restlessness:
            The probability of quitting a job.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the land.

        n_members:
            The number of people, or `None` for one.

        space:
            The land the people live on, whose axes `x` and `y` place them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        food: object = 10.0,
        money: Annotated[object, Quantity('money')] = 0.0,
        loans: Annotated[object, Quantity('credit')] = 0.0,
        age: Annotated[object, NN] = 20.0,
        parent: Annotated[object, Member('people')] = -1.0,
        employer: Annotated[object, Member('businesses')] = -1.0,
        harvested: object = 0.0,
        born: object = -100.0,
        fate: object = ALIVE,
        fertility: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        exploration: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        enterprise: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        restlessness: Annotated[object, RealSet.closed_open(0, oo)] = 0.1,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.food = food
        self.money = money
        self.loans = loans
        self.age = age
        self.parent = parent
        self.employer = employer
        self.harvested = harvested
        self.born = born
        self.fate = fate
        self.fertility = fertility
        self.exploration = exploration
        self.enterprise = enterprise
        self.restlessness = restlessness

    @staticmethod
    def _get_patch_here(agent: AgentViewProtocol) -> PlotView:
        """Return the patch of the cell of an agent."""
        return next(patch for patch in agent.get_agents_here('patches') if isinstance(patch, PlotView))

    @staticmethod
    def _get_cell(agent: AgentViewProtocol) -> tuple[int, ...]:
        """Return the cell of an agent of the lattice."""
        location = agent.location
        if not isinstance(location, tuple):
            error_msg = f'The agent {agent.id} is not on a lattice cell.'
            raise TypeError(error_msg)
        return tuple(int(item) for item in location)

    @staticmethod
    def _wander(agent: SettlerView, system: SystemView, sight: float) -> None:
        """Move to a random cell within sight with the propensity to explore.

        Otherwise move to a neighbouring cell.
        """
        if system.random_state.random() < agent.exploration:
            width, height = system.dimensions or (1, 1)
            reach = int(sight)
            dx, dy = system.random_state.integers(-reach, reach + 1, size=2)
            x, y = SettlerElement._get_cell(agent)
            agent.move_to(((x + int(dx)) % int(width), (y + int(dy)) % int(height)))
            return
        cells = agent.get_neighbor_cells()
        agent.move_to(cells[int(system.random_state.integers(len(cells)))])


class LivingInteraction(Interaction):
    """Life of every person: ageing, eating, dying, having children, and moving or working.

    It is the rule of `SettlerElement` in the phase of living, run by each person in turn. Every step a person eats
    `need` food and starves when its food runs out, and past `lifespan` it dies of old age with probability 1/7. A child
    takes `need` food from its parent and follows it. A fed adult has a child at most once every `spacing` steps, and
    gives it `endowment` food. A person that harvested too little and holds less than `reserve` steps of food moves
    within its `sight`.

    Args:
        label:
            The label of the interaction.

        target:
            The people who live.

        phase:
            The phase the people live in, or `''` for the default phase.

        need:
            The food a person eats in a step.

        maturity:
            The age of adulthood.

        lifespan:
            The age after which death by old age is possible.

        spacing:
            The fewest steps between two children.

        endowment:
            The food a parent gives a newborn child.

        mutation:
            The standard deviation of the mutation of a propensity.

        sight:
            The distance within which a person explores.

        reserve:
            The steps of food below which a person that harvests too little moves.

        monetary:
            One in the monetary economy, where people work and found firms, zero among hunter-gatherers.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'people',
        phase: str = '',
        need: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        maturity: Annotated[float, RealSet.closed_open(0, oo)] = 15.0,
        lifespan: Annotated[float, RealSet.closed_open(0, oo)] = 85.0,
        spacing: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        endowment: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        mutation: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        sight: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        reserve: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        monetary: Annotated[float, RealSet.closed(0, 1)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.phase = phase
        self.need = need
        self.maturity = maturity
        self.lifespan = lifespan
        self.spacing = spacing
        self.endowment = endowment
        self.mutation = mutation
        self.sight = sight
        self.reserve = reserve
        self.monetary = monetary

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of living of every person.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=self._live, label=self.phase)]

    def _feed_child(self, agent: SettlerView, system: SystemView) -> None:
        """Take food from the living parent and follow it."""
        parent = agent.get_referenced('parent')
        if not isinstance(parent, SettlerView):
            return
        need = system.get_parameter('need')
        given = min(need, max(parent.food - need, 0.0))
        parent.food -= given
        agent.food += given
        agent.move_to(parent.location)

    def _breed(self, agent: SettlerView, system: SystemView) -> None:
        """Have a child with mutated propensities at the probability of fertility."""
        endowment, mutation = system.get_parameter('endowment'), system.get_parameter('mutation')
        fed = agent.food >= endowment + system.get_parameter('need')
        spaced = system.time - agent.born >= system.get_parameter('spacing')
        if not (fed and spaced and system.random_state.random() < agent.fertility):
            return
        traits = {
            name: float(np.clip(getattr(agent, name) + system.random_state.normal(0.0, mutation), 0.0, 1.0))
            for name in PROPENSITIES
        }
        agent.food -= endowment
        agent.born = system.time
        agent.create(None, None, food=endowment, age=0.0, parent=float(agent.id), born=system.time, **traits)

    def _work_or_found(self, agent: SettlerView, system: SystemView) -> bool:
        """Quit a job at the restlessness, or found a firm on a free patch with food.

        It returns whether the person is employed.
        """
        if agent.employer >= 0:
            if system.random_state.random() < agent.restlessness:
                agent.employer = -1.0
            return agent.employer >= 0
        if agent.get_agents_here('businesses') or SettlerElement._get_patch_here(agent).food <= 0:
            return False
        if system.random_state.random() >= agent.enterprise:
            return False
        firm = agent.create('businesses', owner=float(agent.id))
        agent.employer = float(firm.id)
        return True

    def _live(self, agent: SettlerView, system: SystemView) -> None:
        """Age, eat, die, have children, and move or work.

        Args:
            agent:
                The person.

            system:
                The system.
        """
        need = system.get_parameter('need')
        agent.age += 1
        adult = agent.age >= system.get_parameter('maturity')
        if not adult:
            self._feed_child(agent, system)
        agent.food -= need
        if agent.food < 0:
            agent.fate = STARVED
            return
        if agent.age > system.get_parameter('lifespan') and system.random_state.random() < OLD_AGE_DEATH:
            agent.fate = AGED
            return
        if not adult:
            return
        self._breed(agent, system)
        employed = system.get_parameter('monetary') > 0 and self._work_or_found(agent, system)
        if not employed and agent.harvested < need and agent.food < system.get_parameter('reserve') * need:
            SettlerElement._wander(agent, system, system.get_parameter('sight'))
        agent.harvested = 0.0


class BusinessElement(Element):
    """Firm on a patch that harvests with its workers and sells food in its shop.

    It pays wages with money it borrows. Every step the workers pool their labour on the firm's patch, the firm pays
    each the wage, borrowing what it lacks from the bank, and pays the interest and a share of the principal of its
    loans. A firm that sold out raises its price, and one with a stock above `stock_limit` lowers it and lays a worker
    off. Otherwise a firm posts vacancies up to the workforce that harvests the whole capacity of its patch, raises the
    wage while a vacancy went unfilled, and lowers it while its sales fall short of its wage bill. Profits above twice
    the wage bill go to the owner, and a firm without a living owner passes to one of its workers.

    Args:
        label:
            The label of the firm or the group.

        money:
            The money the firm holds.

        loans:
            The loans of the firm, negative for its debt.

        stock:
            The food in the shop.

        wage:
            The wage of a worker.

        price:
            The price of a unit of food.

        owner:
            The owner among the people, or -1.

        workers:
            The number of workers in the step.

        vacancies:
            The open vacancies.

        revenue:
            The sales of the step.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the land.

        n_members:
            The number of firms, or `None` for one.

        space:
            The land the firms live on, whose axes `x` and `y` place them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        money: Annotated[object, Quantity('money')] = 0.0,
        loans: Annotated[object, Quantity('credit')] = 0.0,
        stock: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        wage: Annotated[object, RealSet.closed_open(0, oo)] = 4.0,
        price: Annotated[object, RealSet.open(0, oo)] = 1.0,
        owner: Annotated[object, Member('people')] = -1.0,
        workers: Annotated[object, NN] = 1.0,
        vacancies: Annotated[object, NN] = 1.0,
        revenue: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.money = money
        self.loans = loans
        self.stock = stock
        self.wage = wage
        self.price = price
        self.owner = owner
        self.workers = workers
        self.vacancies = vacancies
        self.revenue = revenue

    @staticmethod
    def _get_people_by_id(system: SystemView) -> dict[int, SettlerView]:
        """Return the living people by id.

        They are built once per step in the storage of the caller.
        """
        cached = system.storage.get('people')
        if not isinstance(cached, tuple) or cached[0] != system.time:
            people = {
                person.id: person for person in cast(list[SettlerView], system.get_agents('people')) if person.alive
            }
            cached = (system.time, people)
            system.storage['people'] = cached
        return dict(cached[1])


class ProductionInteraction(Interaction):
    """Production of every firm: harvest with its workers, pay wages and the bank, and adjust.

    It is the rule of `BusinessElement` in the phase of work, run by each firm in turn. Every worker brings `labour`
    and earns its need of food as wages, and every firm pays the interest and a share of the principal of its loans.
    The harvest of a patch loses its resistance first, and a firm posts the vacancies that harvest the whole capacity
    of its patch. A firm that sold out raises its price by the `adjustment`, and one with a stock above `stock_limit`
    lowers it.

    Args:
        label:
            The label of the interaction.

        target:
            The firms that produce.

        patches:
            The patches of land the firms harvest.

        phase:
            The phase the firms produce in, or `''` for the default phase.

        labour:
            The labour of a worker in a step.

        resistance:
            The labour lost to the resistance of every patch before any food is harvested.

        need:
            The parameter of another interaction that holds the food a worker eats in a step, which its wage covers,
            as `'<interaction>.<name>'`, such as `'living.need'`.

        capacity:
            The parameter of another interaction that holds the most food of every patch, as `'<interaction>.<name>'`,
            such as `'regrowth.capacity'`.

        interest:
            The interest rate of loans per step.

        repayment:
            The share of the principal repaid per step.

        adjustment:
            The relative step of a change of price or wage.

        stock_limit:
            The stock above which a firm lowers its price and lays off.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'businesses',
        patches: Role = 'patches',
        phase: str = '',
        labour: Annotated[float, RealSet.open(0, oo)] = 5.0,
        resistance: Annotated[npt.ArrayLike, PerMember('patches'), RealSet.closed_open(0, oo)] = 0.0,
        need: str = 'living.need',
        capacity: str = 'regrowth.capacity',
        interest: Annotated[float, RealSet.closed_open(0, oo)] = 0.003,
        repayment: Annotated[float, RealSet.closed_open(0, oo)] = 0.004,
        adjustment: Annotated[float, RealSet.closed_open(0, oo)] = 0.05,
        stock_limit: Annotated[float, RealSet.closed_open(0, oo)] = 30.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.patches = patches
        self.phase = phase
        self.labour = labour
        self.resistance = resistance
        self.need = need
        self.capacity = capacity
        self.interest = interest
        self.repayment = repayment
        self.adjustment = adjustment
        self.stock_limit = stock_limit

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of production of every firm.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=self._produce, label=self.phase)]

    def _borrow(self, agent: BusinessView, bank: CentralBankView, amount: float) -> None:
        """Borrow an amount the bank creates as money and records as a loan."""
        if amount > 0:
            transfer(bank, agent, amount, 'money')
            transfer(agent, bank, amount, 'loans')

    def _pay_debt(self, agent: BusinessView, bank: CentralBankView, system: SystemView) -> None:
        """Pay the interest and the repayment of the debt.

        The firm borrows anew what it lacks.
        """
        debt = -agent.loans
        interest, principal = system.get_parameter('interest') * debt, system.get_parameter('repayment') * debt
        self._borrow(agent, bank, interest + principal - agent.money)
        transfer(agent, bank, interest + principal, 'money')
        transfer(bank, agent, principal, 'loans')

    def _adjust(
        self,
        agent: BusinessView,
        workers: list[SettlerView],
        patch: PlotView,
        sold_out: bool,
        system: SystemView,
    ) -> None:
        """Adjust the price, the wage, and the workforce.

        They follow the stock, the labour, and the sales.
        """
        step = system.get_parameter('adjustment')
        if sold_out:
            agent.price *= 1 + step
        if agent.stock > system.get_parameter('stock_limit'):
            agent.price *= 1 - step
            agent.vacancies = 0.0
            if len(workers) > 1:
                workers[-1].employer = -1.0
            return
        if agent.vacancies > 0:
            agent.wage *= 1 + step
        if agent.revenue < agent.wage * len(workers):
            agent.wage *= 1 - step
        reach = system.get_parameter(self.capacity, patch) + system.get_parameter('resistance', patch)
        wanted = math.ceil(reach / system.get_parameter('labour')) if workers else 1
        agent.vacancies = float(max(wanted - len(workers), 0))

    def _produce(self, agent: BusinessView, system: SystemView) -> None:
        """Harvest with the workers, pay wages and the bank, and adjust.

        It then pays a dividend to the owner.

        Args:
            agent:
                The firm.

            system:
                The system.
        """
        people = BusinessElement._get_people_by_id(system)
        workers = [person for person in people.values() if person.employer == agent.id]
        bank = cast(list[CentralBankView], system.get_agents('bank'))[0]
        patch = SettlerElement._get_patch_here(agent)
        sold_out = agent.stock <= 0
        for worker in workers:
            worker.move_to(agent.location)
        labour = system.get_parameter('labour') * len(workers)
        harvest = min(patch.food, max(labour - system.get_parameter('resistance', patch), 0.0))
        patch.food -= harvest
        agent.stock += harvest
        bill = agent.wage * len(workers)
        self._borrow(agent, bank, bill - agent.money)
        for worker in workers:
            transfer(agent, worker, agent.wage, 'money')
            worker.harvested = system.get_parameter(self.need)
        self._pay_debt(agent, bank, system)
        self._adjust(agent, workers, patch, sold_out, system)
        agent.workers, agent.revenue = float(len(workers)), 0.0
        owner = agent.get_referenced('owner')
        if not isinstance(owner, SettlerView) and workers:
            owner = workers[0]
            agent.owner = float(owner.id)
        if isinstance(owner, SettlerView) and agent.money > 2 * bill:
            transfer(agent, owner, agent.money - 2 * bill, 'money')


class CommonsInteraction(Interaction):
    """Harvest of the hunter-gatherers.

    The adults of a patch, the people of the age of maturity or older, harvest `min(food, labour - resistance)` with
    the `labour` of each, and everyone on the patch, child or adult, gets an equal share.

    Args:
        label:
            The label of the interaction.

        people:
            The path of the group of people.

        patches:
            The patches of land the people harvest.

        labour:
            The labour of an adult in a step.

        resistance:
            The labour lost to the resistance of every patch before any food is harvested.

        maturity:
            The parameter of another interaction that holds the age of adulthood, as `'<interaction>.<name>'`, such as
            `'living.maturity'`.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        people: Role,
        patches: Role = 'patches',
        labour: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
        resistance: Annotated[npt.ArrayLike, PerMember('patches'), RealSet.closed_open(0, oo)] = 0.0,
        maturity: str = 'living.maturity',
    ) -> None:
        super().__init__(label)
        self.people = people
        self.patches = patches
        self.labour = labour
        self.resistance = resistance
        self.maturity = maturity

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the system in the phase `work`.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context, update=self._harvest, label='work')]

    def _harvest(self, system: SystemView) -> None:
        """Harvest every occupied patch and share the food among the people on it.

        Args:
            system:
                The system view of the interaction.
        """
        cells: dict[tuple[int, ...], list[SettlerView]] = {}
        for person in cast(list[SettlerView], system.get_agents('people')):
            cells.setdefault(SettlerElement._get_cell(person), []).append(person)
        for group in cells.values():
            patch = SettlerElement._get_patch_here(group[0])
            maturity = system.get_parameter(self.maturity)
            labour = system.get_parameter('labour') * sum(person.age >= maturity for person in group)
            harvest = min(patch.food, max(labour - system.get_parameter('resistance', patch), 0.0))
            patch.food -= harvest
            for person in group:
                person.food += harvest / len(group)
                person.harvested = harvest / len(group)


class EstateInteraction(Interaction):
    """Settlement of the estates of the dead, with a census of the step.

    The dead leave their money and loans to an heir. The money and the loans of a dead person go to a random living
    person of its patch, or of anywhere. When nobody lives to inherit them, the dead person stays as an estate that
    holds them. The reporters `births`, `starvations`, and `old_age` count the events of a step.

    Args:
        label:
            The label of the interaction.

        people:
            The path of the group of people.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('births', 'starvations', 'old_age')

    def __init__(
        self,
        label: str,
        *,
        people: Role,
    ) -> None:
        super().__init__(label)
        self.people = people

    def _settle(self, dead: SettlerView, living: list[SettlerView], system: SystemView) -> None:
        """Leave the money and the loans of a dead person to an heir.

        Then remove the person.
        """
        near = [person for person in living if person.location == dead.location] or living
        if near:
            heir = near[int(system.random_state.integers(len(near)))]
            transfer(dead, heir, dead.money, 'money')
            transfer(dead, heir, dead.loans, 'loans')
        if dead.money == 0 and dead.loans == 0:
            dead.remove()

    def _count(self, system: SystemView) -> None:
        """Count the births and deaths of the step and remove the dead.

        Args:
            system:
                The system view of the interaction.
        """
        people = cast(list[SettlerView], system.get_agents('people'))
        living = [person for person in people if person.fate == ALIVE]
        dead = [person for person in people if person.fate != ALIVE]
        system.report('births', float(sum(person.age == 0 for person in living)))
        system.report('starvations', float(sum(person.fate == STARVED for person in dead)))
        system.report('old_age', float(sum(person.fate == AGED for person in dead)))
        for person in dead:
            self._settle(person, living, system)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the system in the phase `census`.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context, update=self._count, label='census')]


class FoodMarketInteraction(MatchingInteraction[SystemView]):
    """Food market in which people short of food buy from the cheapest shop in sight.

    They buy in random order, from stocked shops. A matching of the people, who request their `shortfall` of food for
    `reserve` steps within the budget of their money, with the firms, which provide their stock at their price. The
    market reads the `shortfall` of a person as `reserve * need - food`, and a purchase lowers it by raising the food,
    and it reads the `reserve` of a person, the highest price it pays, as the number `reserve`. Every purchase moves the
    money to the firm, which books it as revenue, and the food to the buyer. Build it with `rule='partner'` and
    `rule_params={'candidates': sight, 'choice': 'score', 'score': FoodMarketInteraction.score, 'value': 'provider'}`,
    whose score prefers the lowest price. Besides the reporters of a matching, the reporter `gdp` sums the value of the
    sales of a step. It takes the arguments of `MatchingInteraction`, and the need and the reserve of the people.

    Args:
        label:
            The label of the interaction.

        requesters:
            The path of the people.

        providers:
            The path of the firms.

        rule:
            The rule of the matching, as `MatchingInteraction` takes it.

        rule_params:
            The settings of the rule, or `None`.

        reserve:
            The names of the reserves of the people and of the firms.

        quantity:
            The names of the quantities of the people and of the firms.

        cap:
            The name of the budget of a person.

        transfers:
            The values a sale moves and their signs.

        phase:
            The phase the market runs in, or `''` for the default phase.

        on_match:
            The function a sale calls, or `None`.

        need:
            The parameter of another interaction that holds the food a person eats in a step, as
            `'<interaction>.<name>'`, such as `'living.need'`.

        steps:
            The steps of food a person buys up to, and the highest price it pays.
    """

    _reports: ClassVar[tuple[str, ...]] = (*MatchingInteraction._reports, 'gdp')

    def __init__(
        self,
        label: str,
        *,
        requesters: Role,
        providers: Role,
        rule: str | Pairing = 'random-search',
        rule_params: Mapping[str, object] | None = None,
        reserve: str | tuple[str, str] = 'reserve',
        quantity: str | tuple[str, str] = 'quantity',
        cap: str = 'cap',
        transfers: Sequence[tuple[str, int]] = (),
        phase: str = '',
        on_match: Callable[..., None] | None = None,
        need: str = 'living.need',
        steps: Annotated[float, RealSet.closed_open(0, oo)] = 5.0,
    ) -> None:
        super().__init__(
            label,
            requesters=requesters,
            providers=providers,
            rule=rule,
            rule_params=rule_params,
            reserve=reserve,
            quantity=quantity,
            cap=cap,
            transfers=transfers,
            phase=phase,
            on_match=on_match,
        )
        self.need = need
        self.steps = steps

    @staticmethod
    def score(person: object, firm: object) -> float:
        """Return the score of a firm for a person, higher for a lower price.

        Args:
            person:
                The person that buys.

            firm:
                The firm that sells.

        Returns:
            score:
                Minus the price of the firm.
        """
        del person
        return -float(firm.price) if isinstance(firm, BusinessView) else -math.inf

    @staticmethod
    def _sell(*, provider: object, quantity: float, value: float, **kwargs: object) -> None:
        """Book the value of a sale as revenue of the firm.

        Args:
            provider:
                The firm that sells.

            quantity:
                The food sold.

            value:
                The price per unit of food.

            **kwargs:
                The other arguments of the match, which the booking does not read.
        """
        del kwargs
        if isinstance(provider, BusinessView):
            provider.revenue += quantity * value

    def _report_matches(self, matches: list[Match], unmatched: float, system: SystemView) -> None:
        """Report the price, the volume, the unmatched quantity, and the sales value.

        The sales are those of the step.

        Args:
            matches:
                The sales of the step.

            unmatched:
                The quantity of both sides left after the sales.

            system:
                The system view of the market.
        """
        super()._report_matches(matches, unmatched, system)
        system.report('gdp', sum(quantity * value for _, _, quantity, value in matches))

    def _get_shortfall(self, person: SettlerView, system: SystemView) -> float:
        """Return the food a person lacks for `steps` steps."""
        return system.get_parameter('steps') * system.get_parameter(self.need) - person.food

    def _read(self, agent: AgentViewProtocol, name: str, default: float, system: SystemView) -> float:
        """Return a state of an agent, the `shortfall` of a person, or the `reserve` price of a person."""
        if name == 'shortfall':
            return self._get_shortfall(cast(SettlerView, agent), system)
        if name == 'reserve' and isinstance(agent, SettlerView):
            return system.get_parameter('steps')
        return super()._read(agent, name, default, system)

    def _settle(self, match: Match, system: SystemView) -> None:
        """Settle a sale and give the buyer the food it bought."""
        super()._settle(match, system)
        if self._get_sides(self.quantity)[0] == 'shortfall':
            requester, _, quantity, _ = match
            person = cast(SettlerView, requester)
            person.food += quantity


class LabourMarketInteraction(MatchingInteraction[SystemView]):
    """Labour market in which unemployed adults take the best-paying vacancy in sight.

    They take it in random order. A matching of the people, who request a job, with the firms, which provide their
    vacancies: a person whose `hireable` limit admits a job takes the firm of the highest wage within its sight that
    still has a vacancy, and moves to it. The market reads the `hireable` limit of a person as unlimited for an
    unemployed adult and as none otherwise. Build it with `rule='partner'` and `rule_params={'candidates': sight,
    'choice': 'score', 'score': LabourMarketInteraction.score, 'value': 'provider'}`. It takes the arguments of
    `MatchingInteraction` and the age of adulthood.

    Args:
        label:
            The label of the interaction.

        requesters:
            The path of the people.

        providers:
            The path of the firms.

        rule:
            The rule of the matching, as `MatchingInteraction` takes it.

        rule_params:
            The settings of the rule, or `None`.

        reserve:
            The names of the reserves of the people and of the firms.

        quantity:
            The names of the quantities of the people and of the firms.

        cap:
            The name of the budget of a person.

        transfers:
            The values a hire moves and their signs.

        phase:
            The phase the market runs in, or `''` for the default phase.

        on_match:
            The function a hire calls, or `None`.

        maturity:
            The parameter of another interaction that holds the age from which a person takes a job, as
            `'<interaction>.<name>'`, such as `'living.maturity'`.
    """

    def __init__(
        self,
        label: str,
        *,
        requesters: Role,
        providers: Role,
        rule: str | Pairing = 'random-search',
        rule_params: Mapping[str, object] | None = None,
        reserve: str | tuple[str, str] = 'reserve',
        quantity: str | tuple[str, str] = 'quantity',
        cap: str = 'cap',
        transfers: Sequence[tuple[str, int]] = (),
        phase: str = '',
        on_match: Callable[..., None] | None = None,
        maturity: str = 'living.maturity',
    ) -> None:
        super().__init__(
            label,
            requesters=requesters,
            providers=providers,
            rule=rule,
            rule_params=rule_params,
            reserve=reserve,
            quantity=quantity,
            cap=cap,
            transfers=transfers,
            phase=phase,
            on_match=on_match,
        )
        self.maturity = maturity

    @staticmethod
    def score(person: object, firm: object) -> float:
        """Return the wage of a firm, the score by which a person prefers it.

        Args:
            person:
                The person who seeks a job.

            firm:
                The firm with a vacancy.

        Returns:
            score:
                The wage of the firm.
        """
        del person
        return float(firm.wage) if isinstance(firm, BusinessView) else -math.inf

    @staticmethod
    def hire(*, requester: object, provider: object, **kwargs: object) -> None:
        """Employ a matched person at its firm and move it there.

        Args:
            requester:
                The person who takes the job.

            provider:
                The firm with the vacancy.

            **kwargs:
                The other arguments of the match, which the hire does not read.
        """
        del kwargs
        person, firm = requester, provider
        if isinstance(person, SettlerView) and isinstance(firm, BusinessView):
            person.employer = float(firm.id)
            person.move_to(firm.location)

    def _read(self, agent: AgentViewProtocol, name: str, default: float, system: SystemView) -> float:
        """Return a state of an agent, or the `hireable` limit of the jobs a person accepts."""
        if name == 'hireable':
            person = cast(SettlerView, agent)
            adult = person.age >= system.get_parameter(self.maturity)
            return math.inf if person.employer < 0 and adult else -math.inf
        return super()._read(agent, name, default, system)


class MetaphoriaSystem(BaseSystem):
    """Gooding's Metaphoria.

    It is a mortal population of hunter-gatherers or of a monetary economy. Patches of a periodic lattice hold food that
    grows back to a random capacity and resist harvesting with a random resistance. People need food every step, age,
    die of starvation or old age, and have children who inherit their propensities to breed, explore, found firms, and
    quit jobs, with mutations, so the propensities evolve under the test of survival. Hunter-gatherers pool the labour
    of the adults on a patch and share the harvest. In the monetary economy firms harvest with paid workers, sell the
    food in shops, and borrow the wages from a bank that creates money as loans, so the money of all holders sums to
    zero at every step. Gooding found the hunter-gatherers stable, and the monetary population smaller and less healthy,
    with money concentrating to a Gini coefficient near 0.5. On land where the hunter-gatherers thrive the monetary
    population dwindles towards extinction, and with abundant food it lives on with persistent starvation.

    The system has the group `patches`, one per cell, the variable group `people`, the reporters `census.births`,
    `census.starvations`, and `census.old_age`, and the observables `population` and `money_gini`. The monetary economy
    adds the variable group `businesses`, the group `bank`, and the reporter `shops.gdp`.

    Args:
        n_people:
            The initial number of adults.

        economy:
            The economy, `'hunter_gatherer'` or `'monetary'`.

        shape:
            The number of patches along each axis.

        max_food:
            The largest capacity of a patch, drawn uniformly from 0.

        max_resistance:
            The largest resistance of a patch, drawn uniformly from 0.

        regrowth:
            The share of the capacity that grows back in a step.

        need:
            The food a person eats in a step.

        labour:
            The labour of an adult in a step.

        interest:
            The interest rate of loans per step.

        repayment:
            The share of the principal repaid per step.

        n_firms:
            The number of firms of the monetary economy at the start, each without an owner until it has a worker.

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
        - Gooding 2019
    """

    _topics = ('agents', 'mortality', 'evolution', 'money', 'hunter-gatherers', 'stock-flow consistent')

    @staticmethod
    def _get_bank_balance(bank: SimpleNamespace) -> float:
        """Return the money the bank has issued plus the loans it holds.

        It is zero when every unit of money is a loan.
        """
        return float(bank.money + bank.loans)

    @staticmethod
    def _get_living(fates: object) -> float:
        """Return the number of living people from their fates."""
        return float(np.sum(np.asarray(fates) == ALIVE))

    @staticmethod
    def _get_money_gini(money: object) -> float:
        """Return the Gini coefficient of the money of people."""
        gini = distribution(np.asarray(money, dtype=float), kind='gini').gini
        return 0.0 if gini is None else gini

    @staticmethod
    def _get_metaphoria_observables(system: System) -> list[Observable]:
        """Return the population, the Gini coefficient of money, and the bank balance.

        The population is the living one, of a monetary economy.
        """
        observables = [
            Observable('population', group='people', variable='fate', kind=MetaphoriaSystem._get_living),
            Observable('money_gini', group='people', variable='money', kind=MetaphoriaSystem._get_money_gini),
        ]
        if any(element.label == 'bank' for element in system.elements):
            observables.append(
                Observable('bank_balance', MetaphoriaSystem._get_bank_balance, group='bank', kind='sum'),
            )
        return observables

    def __init__(
        self,
        *,
        n_people: int = 100,
        economy: str = 'hunter_gatherer',
        shape: Sequence[int] = (20, 20),
        max_food: float = 15.0,
        max_resistance: float = 5.0,
        regrowth: float = 1.0,
        need: float = 2.0,
        labour: float = 5.0,
        interest: float = 0.003,
        repayment: float = 0.004,
        n_firms: int = 5,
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
        self.n_people = n_people
        self.economy = economy
        self.shape = shape
        self.max_food = max_food
        self.max_resistance = max_resistance
        self.regrowth = regrowth
        self.need = need
        self.labour = labour
        self.interest = interest
        self.repayment = repayment
        self.n_firms = n_firms

    def _check(self) -> None:
        """Raise an error for an economy the system cannot take.

        Raises:
            ValidationError:
                The economy is unknown, named in the message.
        """
        super()._check()
        if self.economy not in ECONOMIES:
            error_msg = f'The economy of the system {self.label!r} must be one of {ECONOMIES}, not {self.economy!r}.'
            raise ValidationError(error_msg)

    @staticmethod
    def _pay_dividends(system: SystemView) -> None:
        """Pay the income of the bank, its money plus its loans, to a random person, or firm when nobody lives."""
        banks = cast(list[CentralBankView], system.get_agents('bank'))
        holders: list[SettlerView] | list[BusinessView] = cast(list[SettlerView], system.get_agents('people'))
        if not any(holder.alive for holder in holders):
            holders = cast(list[BusinessView], system.get_agents('businesses'))
        found = cast(Dividends, list(pairs(banks, holders, system.random_state, 'partners')))
        for index in system.random_state.permutation(len(found)):
            bank, holder = found[int(index)]
            income = bank.money + bank.loans
            if bank.alive and holder.alive and income > 0:
                bank.money -= income
                holder.money += income

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        shape = self.shape
        rng = check_random_state(self.random_state)
        shape = tuple(int(item) for item in shape)
        space = LatticeSpace(shape)
        sites = list(np.ndindex(*shape))
        capacity = rng.uniform(0.0, self.max_food, len(sites))
        resistance = rng.uniform(0.0, self.max_resistance, len(sites))
        axes = space.prepare().axes_
        patches = PlotElement(
            'patches',
            food=capacity,
            values=dict(zip(axes, np.array(sites).T, strict=True)),
            n_members=len(sites),
            space=space,
        )
        cells = rng.integers(0, shape, size=(self.n_people, len(shape)))
        traits: dict[str, Array] = {
            name: rng.uniform(0.0, bound, self.n_people) for name, bound in PROPENSITIES.items()
        }
        people = SettlerElement(
            'people',
            age=rng.integers(15, 40, self.n_people).astype(float),
            **traits,
            values=dict(zip(axes, cells.T, strict=True)),
            n_members=self.n_people,
            space=space,
        )
        firms = rng.integers(0, shape, size=(self.n_firms, len(shape)))
        businesses = BusinessElement(
            'businesses',
            values=dict(zip(axes, firms.T, strict=True)),
            n_members=self.n_firms,
            space=space,
        )
        bank = CentralBankElement('bank', values=dict.fromkeys(axes, 0), n_members=1, space=space)
        economy = [businesses, bank] if self.economy == 'monetary' else []
        jobs = LabourMarketInteraction(
            'jobs',
            requesters='people',
            providers='businesses',
            rule='partner',
            rule_params={
                'candidates': SIGHT,
                'choice': 'score',
                'score': LabourMarketInteraction.score,
                'value': 'provider',
            },
            reserve=('hireable', 'reserve'),
            quantity=('quantity', 'vacancies'),
            phase='hiring',
            on_match=LabourMarketInteraction.hire,
        )
        living = LivingInteraction(
            'living',
            phase='living',
            need=self.need,
            sight=SIGHT,
            monetary=float(self.economy == 'monetary'),
        )
        production = ProductionInteraction(
            'production',
            phase='work',
            labour=self.labour,
            resistance=resistance,
            interest=self.interest,
            repayment=self.repayment,
        )
        shops = FoodMarketInteraction(
            'shops',
            requesters='people',
            providers='businesses',
            rule='partner',
            rule_params={
                'candidates': SIGHT,
                'choice': 'score',
                'score': FoodMarketInteraction.score,
                'value': 'provider',
            },
            reserve=('reserve', 'price'),
            quantity=('shortfall', 'stock'),
            cap='money',
            transfers=(('money', -1),),
            phase='market',
            on_match=FoodMarketInteraction._sell,
        )
        dividends = Interaction(
            'dividends',
            roles={'bank': 'bank', 'people': 'people', 'businesses': 'businesses'},
            laws=lambda s: [DynamicLaw(target=s, update=MetaphoriaSystem._pay_dividends, label='banking')],
        )
        exchange: list[BaseInteraction] = (
            [CommonsInteraction('commons', people='people', labour=self.labour, resistance=resistance)]
            if self.economy == 'hunter_gatherer'
            else [jobs, dividends, shops]
        )
        exchanged = ('banking', 'hiring', 'market')
        phases = [name for name in PHASES if self.economy == 'monetary' or name not in exchanged]
        system = System(
            self.label,
            elements=[patches, people, *economy],
            interactions=[
                RegrowthInteraction(
                    'regrowth',
                    target='patches',
                    state='food',
                    capacity=capacity,
                    growth=self.regrowth,
                    relative=True,
                    phase='growth',
                ),
                living,
                *([production] if self.economy == 'monetary' else []),
                *exchange,
                EstateInteraction('census', people='people'),
            ],
            space=space,
            solver=MesaSolver(phases={name: {'laws': [name]} for name in phases}),
        )
        return system.set_params(observables=tuple(MetaphoriaSystem._get_metaphoria_observables(system)))


SYSTEM = 'metaphoria'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/population', name='population', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(
            origin='/reporters',
            contents=['/reporters/census.births', '/reporters/census.starvations'],
            name='births and starvations',
            axis_x=rrb.TimeAxis(view_range=whole_run),
        ),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = MetaphoriaSystem(n_people=100, economy='hunter_gatherer', random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=250)

# %%
# Hunter-gatherers against a monetary economy
# -------------------------------------------
# Gooding (2019) ran both organisations on the same land with the same people. In the monetary economy firms harvest
# with paid workers, sell food in shops, and borrow their wages from a bank that creates money as loans. On land where
# the hunter-gatherers thrive, the monetary population should dwindle towards extinction. With abundant food, 50 units
# per patch and no resistance, it should live on while people still starve every step, and money should concentrate,
# with a Gini coefficient above the 0.5 that Gooding reports. The money of all holders, the bank's issued money
# included, should sum to zero.

monetary = MetaphoriaSystem(n_people=100, economy='monetary', random_state=0)
scarce = monetary.prepare().simulate(horizon=150)
rich = MetaphoriaSystem(n_people=100, economy='monetary', max_food=50.0, max_resistance=0.0, random_state=0)
abundant = rich.prepare().simulate(horizon=150)
holders = [abundant.get_agents(group, 150).values for group in ('people', 'businesses', 'bank')]
net_money = sum(np.sum(values['money']) for values in holders)

fig, (populations, money) = plt.subplots(1, 2, figsize=(11, 4))
populations.plot(trajectory.times[:151], trajectory.get_values('population')[:151], label='hunter-gatherers')
populations.plot(scarce.times, scarce.get_values('population'), label='monetary')
populations.plot(abundant.times, abundant.get_values('population'), label='monetary, abundant food')
populations.set_xlabel('step')
populations.set_ylabel('population')
populations.set_title('Money dwindles where gatherers thrive')
populations.legend()
money.plot(abundant.times, abundant.get_values('money_gini'), label='Gini coefficient of money')
starved = np.nan_to_num(abundant.get_values('census.starvations')) / np.maximum(abundant.get_values('population'), 1)
money.plot(abundant.times, starved, label='starvations per person')
money.axhline(0.5, color='gray', linestyle='--', linewidth=0.8, label='Gini of 0.5 (Gooding)')
money.set_xlabel('step')
money.set_ylabel('share')
money.set_title(f'Abundant food, net money {net_money:.1e}')
money.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. Hunter-gatherers thrive where money dies out, the monetary economy with
# abundant food lives with starvation and matches all money by loans, an unknown economy is rejected, and the living
# alone holds the need. The regrowth of the land adds an amount, or a share of the capacity, up to each capacity.

check_system(MetaphoriaSystem(n_people=100, economy='hunter_gatherer', random_state=0))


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


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


def _metaphoria(until, invariants=None, **arguments):
    """Return the trajectory of Metaphoria with its standard observables."""
    system = MetaphoriaSystem(n_people=100, random_state=0, **arguments)
    composite = _configured(system.prepare().system_, invariants=invariants)
    return _run(composite, until, observables=system.prepare().observables_)


gatherers = _metaphoria(150).get_values('population')
monetary_population = _metaphoria(150, economy='monetary').get_values('population')
assert gatherers[100:].min() > 50
assert monetary_population[-1] < gatherers[-1] / 4

lending = _metaphoria(100, {'bank_balance': 1e-6}, economy='monetary', max_food=50.0, max_resistance=0.0)
assert lending.get_values('population')[-1] > 100
assert np.nansum(lending.get_values('census.starvations')) > 0
assert lending.get_values('money_gini')[-1] > 0.3
holders = [lending.get_agents(group, 100).values for group in ('people', 'businesses', 'bank')]
money_held = sum(np.sum(values['money']) for values in holders)
loans = sum(np.sum(values['loans']) for values in holders)
assert abs(money_held) < 1e-6 * np.sum(holders[2]['loans'])
assert abs(loans) < 1e-6 * np.sum(holders[2]['loans'])
assert np.sum(holders[2]['loans']) > 0

with expect_error(ValueError, 'economy'):
    MetaphoriaSystem(economy='barter', random_state=0).prepare()

composite = MetaphoriaSystem(n_people=100, economy='monetary', random_state=0).prepare().system_
params = composite.get_params()
assert (params['production__need'], params['shops__need'], params['jobs__maturity']) == (
    'living.need',
    'living.need',
    'living.maturity',
)
assert params['regrowth__capacity'].shape == params['production__resistance'].shape == (400,)
harvested = composite.set_params(living__need=3.0).prepare().simulate(horizon=5).get_agents('people', 5)
employed = harvested.values['employer'] >= 0
assert set(harvested.values['harvested'][employed].tolist()) <= {0.0, 3.0}


def _regrow(regrowth):
    """Return the levels of two stocks over three steps of a regrowth, one row per frame."""
    stocks = Element('stocks', values={'level': [0.0, 3.0]}, n_members=2)
    run = System(elements=[stocks], interactions=[regrowth], random_state=0).prepare().simulate(horizon=3)
    return np.array([run.get_agents('stocks', frame).values['level'] for frame in range(4)])


def _levels(*, relative):
    """Return the levels of two stocks over three steps of regrowth, one row per frame."""
    return _regrow(
        RegrowthInteraction('regrowth', target='stocks', state='level', capacity=4.0, growth=1.5, relative=relative),
    )


levels = _levels(relative=False)
np.testing.assert_allclose(levels[:, 0], [0.0, 1.5, 3.0, 4.0])
np.testing.assert_allclose(levels[:, 1], [3.0, 4.0, 4.0, 4.0])
np.testing.assert_allclose(_levels(relative=True)[:, 0], [0.0, 4.0, 4.0, 4.0])
regrowth = RegrowthInteraction('regrowth', target='stocks', state='level', capacity=[2.0, 5.0], growth=1.5)
np.testing.assert_allclose(_regrow(regrowth)[-1], [2.0, 5.0])
np.testing.assert_allclose(_regrow(regrowth.set_params(capacity=[1.0, 3.5]))[-1], [1.0, 3.5])
