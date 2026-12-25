"""
# Tragedy of the commons

Twenty herders graze their cows on one meadow, and each adds a cow whenever a cow pays more than its upkeep. The herd
outgrows the grass, the meadow is grazed bare within a dozen steps, the cows starve, and the herd crashes after it,
in cycles of boom and bust.
"""

# %%
# The meadow is a 20 by 20 grid of cells, each holding up to 2 units of grass that grow back logistically at the rate
# 0.2. Every step a matching law pairs every cow with the free cell of most grass in its reach, the cow eats up to one
# unit there, burns half a unit, and earns its herder milk for what it ate, and a cow that runs out of energy dies.
# Then every herder whose cows earned more than their upkeep adds one. Nobody regulates the herd. The blueprint shows
# the grass on the meadow and the size of the herd.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast, runtime_checkable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.economics.policy import PolicyRuleInteraction
from shared.general.agents import BirthDeathInteraction
from shared.general.matching import MatchingInteraction
from shared.general.matching.types import Match
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.components.laws.utils import transfer
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.components.types import AgentViewProtocol, Pairing, SystemViewProtocol
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, MesaSolver, SystemView
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import SimulationError, ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Member, Observable, PerMember, Role, check_random_state

UNLIMITED = 1e9
OBSERVABLES = (
    Observable('grass', group='meadow', variable='grass', kind='sum'),
    Observable('herd', group='cows', variable='energy', kind='count'),
    Observable('quota', group='herders', variable='quota', kind='mean'),
)


@runtime_checkable
class HerderView(AgentViewProtocol, Protocol):
    """Herder as the rules see it, with its `income` and `herd` of the step and its `quota`."""

    income: float
    herd: float
    quota: float


class HerderElement(Element):
    """Herder who adds a cow whenever a cow earned more than its upkeep.

    It sells one when the herd exceeds its quota. The life cycle `investment` of the system buys a cow, at a random
    cell, or sells the first cow the herder owns, and two maps clear the income and the herd the grazing tallies, all
    member interactions in the phase of herding.

    Args:
        label:
            The label of the agent or group.

        income:
            The milk income of the herder in the last step.

        herd:
            The number of cows of the herder in the last step.

        quota:
            The largest herd of a herder, which a regulator may change.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the meadow.

        n_members:
            The number of herders, or `None` for one.

        space:
            The meadow the herders live on, whose axes `x` and `y` place them, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        income: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        herd: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        quota: Annotated[object, RealSet.open(0, oo)] = UNLIMITED,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.income = income
        self.herd = herd
        self.quota = quota


@runtime_checkable
class CowView(AgentViewProtocol, Protocol):
    """Cow as the grazing sees it: the number of its `owner` and its `energy`."""

    owner: float
    energy: float


class CowElement(Element):
    """Cow of a herder that gains the energy of the grass it eats.

    It burns its metabolism, and starves without food.

    Args:
        label:
            The label of the agent or group.

        owner:
            The herder that owns the cow among the herders.

        energy:
            The energy of the cow.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the meadow.

        n_members:
            The number of cows, or `None` for one.

        space:
            The meadow the cows live on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {'color_by': 'energy'})

    def __init__(
        self,
        label: str,
        *,
        owner: Annotated[object, Member('herders')] = -1.0,
        energy: object = 4.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.owner = owner
        self.energy = energy


@runtime_checkable
class PastureView(AgentViewProtocol, Protocol):
    """Pasture as the rules see it.

    It holds its `grass`.
    """

    grass: float


class PastureElement(Element):
    """Cell of the meadow whose grass grows back logistically by `RegrassingInteraction`.

    When it is grazed bare, the grass grows from a seed bank. The regrowth holds the capacity of every cell.

    Args:
        label:
            The label of the agent or group.

        grass:
            The grass on the cell.

        values:
            Further values by name, such as the cells `x` and `y` of the members on the meadow.

        n_members:
            The number of pastures, or `None` for one.

        space:
            The meadow the pastures live on, whose axes `x` and `y` place them, or `None`.
    """

    _visual = ('agents', {'color_by': 'grass', 'color_range': (0.0, 2.0)})

    def __init__(
        self,
        label: str,
        *,
        grass: Annotated[object, RealSet.closed_open(0, oo)] = 2.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.grass = grass


class RegrassingInteraction(Interaction):
    """Logistic regrowth of the grass of every pasture, from a seed bank when it is bare.

    The grass `G` of a pasture of capacity `K` grows by `r S (1 - S / K)` up to `K`, with the stand `S` the larger of
    `G` and the seed share of the capacity, so a bare cell grows back. The rate `r` is `regrowth` and the seed share
    is `seed`.

    Args:
        label:
            The label of the interaction.

        target:
            The pastures whose grass grows.

        phase:
            The phase the grass grows in, or `''` for the default phase.

        regrowth:
            The logistic growth rate of the grass.

        seed:
            The share of the capacity that grows back as if it stood on a bare cell.

        capacity:
            The most grass every pasture holds.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'meadow',
        phase: str = '',
        regrowth: Annotated[object, RealSet.closed_open(0, oo)] = 0.2,
        seed: Annotated[object, RealSet.closed_open(0, oo)] = 0.05,
        capacity: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 2.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.phase = phase
        self.regrowth = regrowth
        self.seed = seed
        self.capacity = capacity

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the regrowth rule of every pasture.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [DynamicLaw(target=context.target, update=self._grow, label=self.phase)]

    def _grow(self, agent: PastureView, system: SystemView) -> None:
        """Grow the grass logistically up to the capacity.

        Args:
            agent:
                The pasture.

            system:
                The system.
        """
        capacity = system.get_parameter('capacity', agent)
        stand = max(agent.grass, system.get_parameter('seed') * capacity)
        growth = system.get_parameter('regrowth') * stand * (1 - stand / capacity)
        agent.grass = min(capacity, agent.grass + growth)


class GrazingInteraction(MatchingInteraction[SystemView]):
    """Grazing of the meadow, a matching of the cows with the pastures.

    After the matching every cow eats and burns energy. The rule of the matching pairs the cows with the pastures, such
    as `rule='partner'` with `rule_params={'candidates': 'local', 'choice': 'score', 'score': GrazingInteraction.score,
    'value': 'provider'}`, which pairs every cow,
    in random order, with the free pasture of most grass in its cell or the cells around it, ties broken at random. A
    pasture takes one cow, its default quantity of one unit. Every matched cow moves to its pasture and eats up to its
    appetite as a transfer of grass to its energy, and its herder earns milk for what it ate. Then every cow burns its
    metabolism and counts in the herd of its herder, and a cow whose energy runs out dies.

    Args:
        label:
            The label of the grazing.

        requesters:
            The path of the group of cows.

        providers:
            The path of the group of pastures.

        rule:
            The name of the algorithm that pairs the cows with the pastures, as in `MatchingInteraction`.

        rule_params:
            The settings of the rule, or `None` for its defaults.

        phase:
            The phase the grazing runs in.

        herders:
            The path of the group of herders.

        appetite:
            The most grass a cow eats in a step.

        metabolism:
            The energy a cow burns in a step.

        milk:
            The income of a herder per unit of grass its cows eat.
    """

    def __init__(
        self,
        label: str,
        *,
        requesters: Role,
        providers: Role,
        rule: str | Pairing = 'random-search',
        rule_params: Mapping[str, object] | None = None,
        phase: str = 'grazing',
        herders: Role,
        appetite: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        metabolism: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        milk: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(
            label,
            requesters=requesters,
            providers=providers,
            rule=rule,
            rule_params=rule_params,
            phase=phase,
        )
        self.herders = herders
        self.appetite = appetite
        self.metabolism = metabolism
        self.milk = milk

    @staticmethod
    def score(cow: object, pasture: object) -> float:
        """Return the score of a pasture for a cow, the grass on the pasture.

        Args:
            cow:
                The agent view of the cow.

            pasture:
                The agent view of the pasture.

        Returns:
            score:
                The grass on the pasture, or minus infinity for an agent that is not a pasture.
        """
        del cow
        return float(pasture.grass) if isinstance(pasture, PastureView) else -np.inf

    @staticmethod
    def _get_herder(cow: CowView) -> HerderView:
        """Return the herder that owns a cow, which its value `owner` names."""
        herder = cow.get_referenced('owner')
        if not isinstance(herder, HerderView):
            error_msg = f'Cow {cow.id} names no herder as its owner.'
            raise SimulationError(error_msg)
        return herder

    def _settle(self, match: Match, system: SystemView) -> None:
        """Move the cow of a match to its pasture and feed it.

        Its herder is paid for what it ate.

        Args:
            match:
                The match of a cow with a pasture.

            system:
                The system view of the grazing.
        """
        cow, pasture, _, _ = match
        if not isinstance(cow, CowView) or not isinstance(pasture, PastureView):
            return
        cow.move_to(pasture.location)
        eaten = min(pasture.grass, system.get_parameter('appetite'))
        transfer(pasture, cow, eaten, 'grass', 'energy')
        self._get_herder(cow).income += system.get_parameter('milk') * eaten

    def _match(self, system: SystemView) -> None:
        """Pair and feed the cows, then let every cow burn its metabolism.

        Every cow is counted in its herd, and it starves.

        Args:
            system:
                The system view of the grazing.
        """
        super()._match(system)
        for cow in cast(list[CowView], system.get_agents('requesters')):
            cow.energy -= system.get_parameter('metabolism')
            self._get_herder(cow).herd += 1
            if cow.energy < 0:
                cow.remove()


class QuotaRegulatorInteraction(PolicyRuleInteraction[SystemView]):
    """Regulator of the quota of cows per herder.

    It halves the quota when the grass runs short and raises it when it recovers. The quota is the value `quota` of
    every herder. It halves, down to one cow, when the grass falls below the share `low` of the capacity of
    the meadow, and grows by one cow when the grass is above the share `high`. Without regulation it stays as it is.

    Args:
        label:
            The label of the regulator.

        phase:
            The phase the regulator acts in.

        regulated:
            One when the regulator changes the quota, zero otherwise.

        low:
            The share of the capacity of the meadow below which the quota halves.

        high:
            The share of the capacity of the meadow above which the quota rises by one cow.

        capacity:
            The parameter of another interaction that holds the capacity of every pasture, as `'<interaction>.<name>'`,
            such as `'regrowth.capacity'`.
    """

    def __init__(
        self,
        label: str,
        *,
        phase: str = '',
        regulated: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        low: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        high: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        capacity: str = 'regrowth.capacity',
    ) -> None:
        super().__init__(label, phase=phase)
        self.regulated = regulated
        self.low = low
        self.high = high
        self.capacity = capacity

    def _act(self, system: SystemView) -> None:
        """Change the quota with the share of grass left on the meadow.

        Args:
            system:
                The system view of the regulator.
        """
        if not system.get_parameter('regulated'):
            return
        pastures = cast(list[PastureView], system.get_agents('meadow'))
        capacity = sum(system.get_parameter(self.capacity, pasture) for pasture in pastures)
        share = sum(pasture.grass for pasture in pastures) / capacity
        for herder in cast(list[HerderView], system.get_agents('herders')):
            if share < system.get_parameter('low'):
                herder.quota = max(1.0, float(np.floor(herder.quota / 2)))
            elif share > system.get_parameter('high'):
                herder.quota += 1


class TragedyOfTheCommonsSystem(BaseSystem):
    """Herders whose cows graze a shared meadow, until the grass collapses.

    Each herder adds cows while a cow pays. Every step every cow moves to the richest pasture it can reach, eats, and
    earns its herder milk, and the grass grows back logistically. Every herder adds a cow whenever a cow earned more
    than its upkeep, since the gain of a cow goes to its herder while the cost of the grass it eats falls on all. With
    more herders than the meadow carries, the herd grows past what the grass sustains, the grass collapses below a tenth
    of its capacity, and the cows starve, so the herd shrinks after it. A regulator with an adaptive quota of cows per
    herder, lowered when the grass runs short and raised when it recovers, keeps the meadow from collapse (Hamill and
    Gilbert 2016 sec. 10.2).

    The system has the groups `meadow`, `cows`, and `herders`, whose adaptive parameter `quota` the regulator
    `regulator` changes, and the grazing `grazing`.

    Args:
        n_herders:
            The number of herders.

        shape:
            The number of columns and rows of the meadow.

        n_cows:
            The initial number of cows of every herder.

        quota:
            The initial quota of cows per herder of a regulator that adapts it, or `None` for no regulation.

        regrowth:
            The logistic growth rate of the grass.

        capacity:
            The most grass a cell holds.

        upkeep:
            The cost of keeping a cow for a step.

        newborn:
            The energy of a new cow.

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
        - Hamill and Gilbert 2016 sec. 10.2
        - Hardin 1968
    """

    _topics = ('commons', 'agents', 'overgrazing', 'regulation', 'grid')

    @staticmethod
    def _get_pays(herder: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether a cow of a herder earned more than its upkeep in the last step.

        The herd must also be below quota.
        """
        if not isinstance(herder, HerderView):
            return False
        upkeep = system.get_parameter('upkeep')
        earning = herder.income / herder.herd if herder.herd else upkeep + 1
        return earning > upkeep and herder.herd < herder.quota

    @staticmethod
    def _get_exceeds(herder: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether the herd of a herder in the last step exceeds its quota.

        The herder then sells a cow.
        """
        del system
        return isinstance(herder, HerderView) and herder.herd > herder.quota

    @staticmethod
    def _get_owns(herder: AgentViewProtocol, cow: AgentViewProtocol) -> bool:
        """Return whether a herder owns a cow.

        The value `owner` of the cow names the herder.
        """
        return cow.get_referenced('owner') is herder

    @staticmethod
    def _get_calf(herder: AgentViewProtocol | None, system: SystemViewProtocol) -> dict[str, object]:
        """Return the owner and the energy `newborn` of a new cow of a herder."""
        if not isinstance(herder, HerderView):
            return {}
        return {'owner': float(herder.id), 'energy': system.get_parameter('newborn')}

    @staticmethod
    def _get_cell(herder: AgentViewProtocol | None, system: SystemViewProtocol) -> tuple[int, ...]:
        """Return a random cell of the meadow, where a new cow starts."""
        del herder
        return tuple(int(system.random_state.integers(int(size))) for size in system.dimensions or ())

    @staticmethod
    def _clear(herder: HerderView, system: SystemView) -> None:
        """Clear the income and the herd a herder starts a step with."""
        del system
        herder.income = 0.0
        herder.herd = 0.0

    def __init__(
        self,
        *,
        n_herders: int = 20,
        shape: Sequence[int] = (20, 20),
        n_cows: int = 1,
        quota: float | None = None,
        regrowth: float = 0.2,
        capacity: float = 2.0,
        upkeep: float = 0.3,
        newborn: float = 4.0,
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
        self.n_herders = n_herders
        self.shape = shape
        self.n_cows = n_cows
        self.quota = quota
        self.regrowth = regrowth
        self.capacity = capacity
        self.upkeep = upkeep
        self.newborn = newborn

    def _check(self) -> None:
        """Raise an error for a negative upkeep or a newborn energy that is not positive.

        Raises:
            ValidationError:
                The upkeep is negative or the newborn energy is not positive, named in the message.
        """
        super()._check()
        if self.upkeep < 0:
            error_msg = f'The upkeep of the system {self.label!r} must not be negative, not {self.upkeep!r}.'
            raise ValidationError(error_msg)
        if self.newborn <= 0:
            error_msg = f'The newborn energy of the system {self.label!r} must be positive, not {self.newborn!r}.'
            raise ValidationError(error_msg)

    def _get_investment(self) -> list[BirthDeathInteraction | Interaction]:
        """Return the member interactions of a herder.

        They buy or sell a cow, then clear its income and herd, one herder after the other. The purchase holds the
        `upkeep` of a cow and the `newborn` energy of a new one.
        """
        return [
            BirthDeathInteraction(
                'investment',
                target='herders',
                group='cows',
                birth=TragedyOfTheCommonsSystem._get_pays,
                values=TragedyOfTheCommonsSystem._get_calf,
                placement=TragedyOfTheCommonsSystem._get_cell,
                cull=TragedyOfTheCommonsSystem._get_exceeds,
                kin=TragedyOfTheCommonsSystem._get_owns,
                schedule='member',
                phase='herding',
                params={'upkeep': self.upkeep, 'newborn': self.newborn},
            ),
            Interaction(
                'clearing',
                roles={'target': 'herders'},
                laws=lambda s: [DynamicLaw(target=s.target, update=TragedyOfTheCommonsSystem._clear, label='herding')],
            ),
        ]

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        rng = check_random_state(self.random_state)
        cells = [(x, y) for x in range(self.shape[0]) for y in range(self.shape[1])]
        space = LatticeSpace(tuple(self.shape), boundary='periodic', metric='chebyshev')
        xs, ys = np.array(cells).T
        meadow = PastureElement(
            'meadow',
            grass=self.capacity,
            values={'x': xs, 'y': ys},
            n_members=len(cells),
            space=space,
        )
        herders = HerderElement(
            'herders',
            quota=UNLIMITED if self.quota is None else self.quota,
            values={'x': 0, 'y': 0},
            n_members=self.n_herders,
            space=space,
        )
        n_cows = self.n_herders * self.n_cows
        places = rng.integers(len(cells), size=n_cows)
        herd = CowElement(
            'cows',
            owner=np.repeat(np.arange(self.n_herders), self.n_cows),
            values={'x': xs[places], 'y': ys[places]},
            n_members=n_cows,
            space=space,
        )
        regulator = QuotaRegulatorInteraction('regulator', phase='herding', regulated=float(self.quota is not None))
        grazing = GrazingInteraction(
            'grazing',
            requesters='cows',
            providers='meadow',
            rule='partner',
            rule_params={
                'candidates': 'local',
                'choice': 'score',
                'score': GrazingInteraction.score,
                'value': 'provider',
            },
            herders='herders',
        )
        return System(
            self.label,
            elements=[meadow, herd, herders],
            interactions=[
                grazing,
                RegrassingInteraction('regrowth', phase='growth', regrowth=self.regrowth, capacity=self.capacity),
                *self._get_investment(),
                regulator,
            ],
            space=space,
            solver=MesaSolver(
                phases={
                    'grazing': {'laws': ['grazing']},
                    'growth': {'laws': ['growth']},
                    'herding': {'laws': ['herding']},
                },
            ),
        )


SYSTEM = 'tragedy_of_the_commons'
STEPS = 100

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/grass', name='grass on the meadow', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(origin='/herd', name='cows', axis_x=rrb.TimeAxis(view_range=whole_run)),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = TragedyOfTheCommonsSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=STEPS)

# %%
# A regulator saves the meadow
# ----------------------------
# Hardin (1968) argued that a commons open to all is overused, since every user gains the whole benefit of one more
# animal but bears only a share of its cost (Hamill and Gilbert 2016 sec. 10.2). Without regulation the grass should
# fall below a tenth of its capacity and the herd should crash after it. A regulator that halves a quota of cows per
# herder whenever the grass falls below half of its capacity, and raises it by one cow above 80%, should keep the
# grass above a quarter of its capacity and a steady herd.

regulated_system = TragedyOfTheCommonsSystem(quota=2.0, random_state=0)
regulated = regulated_system.prepare().simulate(horizon=STEPS)
fig, (grass, herd) = plt.subplots(1, 2, figsize=(11, 4))
for label, run in (('open access', trajectory), ('regulated quota', regulated)):
    grass.plot(run.times, run.get_values('grass') / run.get_values('grass')[0], label=label)
    herd.plot(run.times, run.get_values('herd'), label=label)
grass.axhline(0.1, color='grey', linestyle=':', label='a tenth of the capacity')
grass.set_xlabel('step')
grass.set_ylabel('grass as a share of the capacity')
grass.set_title('Open access grazes the meadow bare')
grass.legend()
herd.set_xlabel('step')
herd.set_ylabel('cows')
herd.set_title('The herd booms and crashes')
herd.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system runs as every system must, an unregulated meadow collapses while an adaptive quota keeps its grass, and
# the investment and the regrowth hold their upkeep, newborn energy, and capacity.

check_system(TragedyOfTheCommonsSystem(random_state=0))

unregulated = TragedyOfTheCommonsSystem(random_state=0).prepare().simulate(horizon=60)
capacity = unregulated.get_values('grass')[0]
collapse = int(np.argmax(unregulated.get_values('grass') < 0.1 * capacity))
assert unregulated.get_values('grass')[collapse] < 0.1 * capacity
herd = unregulated.get_values('herd')
assert herd[collapse:].min() < 0.5 * herd[: collapse + 1].max()

regulated = TragedyOfTheCommonsSystem(quota=2.0, random_state=0).prepare().simulate(horizon=60)
assert regulated.get_values('grass').min() > 0.1 * regulated.get_values('grass')[0]
assert np.diff(regulated.get_values('quota')).any()

small = TragedyOfTheCommonsSystem(n_herders=4, shape=(6, 6), random_state=0).prepare().system_
params = small.get_params()
assert (params['investment__upkeep'], params['investment__newborn']) == (0.3, 4.0)
herd = small.set_params(investment__upkeep=1e9).prepare().simulate(horizon=5).get_values('herd')
assert herd.max() == herd[0]

with expect_error(ValidationError, 'upkeep'):
    TragedyOfTheCommonsSystem(upkeep=-1.0).prepare()

tiny = TragedyOfTheCommonsSystem(n_herders=2, shape=(4, 4), random_state=0).prepare().system_
assert tiny.get_params()['regulator__capacity'] == 'regrowth.capacity'
bounded = tiny.set_params(regrowth__capacity=np.full(16, 0.5)).prepare().simulate(horizon=5)
assert bounded.get_agents('meadow', 5).values['grass'].max() <= 0.5
