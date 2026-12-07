"""Define the interaction by which agents give birth to offspring and die."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import ClassVar

from ....core import Tags
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.errors import ValidationError
from ....core.types import Role

PLACEMENTS = ('here', 'neighbor')
SCHEDULES = ('sequential', 'random-sequential', 'member')
PICKS = ('first', 'random')


type Chance = float | Callable[..., float]
type Count = int | Callable[..., int]
type Mutation = Callable[[dict[str, object], SystemViewProtocol], dict[str, object]]
type Arrival = float | Callable[..., float]
type Values = Callable[..., Mapping[str, object]]
type Placement = str | Callable[..., object]
type Kinship = Callable[..., object]


class BirthDeathInteraction(Interaction):
    """An interaction by which the agents of a group give birth to offspring and die.

    At every step of discrete time each agent acts once, by `schedule`. An agent dies with the probability `death`. An
    agent that survives gives birth with the probability `birth`, or as many times as a Poisson number of mean `rate`,
    and every birth creates `offspring` new agents of `group`, or of the group of the parent. A probability is a number
    or a function of the agent and the system view, and a function that returns a condition gives probability one where
    it holds. The new agents stand where `placement` says: in the cell of the parent, in a free neighbouring cell, or
    where a function returns.

    A new agent copies the states `inherit` of its parent, takes the values that `values(parent, system)` returns, and
    shares the states `split` with its parent, which keeps the share `keep`. Then `mutate` may change its values.
    Further options reset or replace the parent, renew a dying agent in place, cull a member of a kin group, and add
    arrivals without a parent, as their arguments describe. The process reports the `births`, `deaths`, and `arrivals`
    of every step.

    Unlike a `JumpLaw`, which changes numeric states of a fixed set of members, it adds and removes agents, each with
    states of its own. Choose it when a population of individuals grows, shrinks, and passes traits to offspring.

    It appears in many fields. Rabbits breed and wolves starve in a predator and prey model, cells divide and die in a
    tumour, firms enter and exit a market, and households form and dissolve in a model of demography.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the variable group whose agents give birth and die.

        birth:
            The probability that an agent gives birth in a step, or `None` for no births by probability.

        death:
            The probability that an agent dies in a step, or `None` for no deaths.

        rate:
            The mean number of births of an agent in a step, a number or a function, or `None` for no births by rate.

        offspring:
            The number of new agents of a birth.

        placement:
            Where a new agent stands, `'here'`, `'neighbor'`, or a function of the parent, `None` for an arrival, and
            the system view that returns its location.

        inherit:
            The names of the states a new agent copies from its parent.

        split:
            The names of the states the parent shares with its offspring.

        mutate:
            A function of the values of a new agent and the system view that returns its values, or `None`.

        schedule:
            The order of the agents, `'sequential'`, `'random-sequential'`, or `'member'`.

        phase:
            The phase of the step the process runs in, or `None` for the default phase.

        group:
            The path of the variable group the new agents join, or `None` for the group of the target.

        values:
            A function of the parent, `None` for an arrival, and the system view that returns values of a new agent by
            state name, or `None`.

        keep:
            The share of every split state the parent keeps, a number or a function, or `None` for an equal share.

        reset:
            The values a parent takes after it gives birth, by state name, or `None`.

        replace:
            Whether a parent that gives birth is removed.

        renew:
            Whether an agent that dies is renewed in place instead of removed.

        cull:
            The probability that an agent removes one member of `group`, or of the target without a group, in a
            step, or `None` for no removals.

        kin:
            A function of an agent and a member of `group` that returns whether the agent may remove the member, or
            `None` for every member.

        arrival:
            The mean number of new agents that arrive in a step without a parent, or `None` for no arrivals.

        pick:
            Which member of `group` a removal takes among those it may remove, `'first'` or `'random'`.

        params:
            The model parameters its functions read with `system.get_parameter(name)`, such as `{'upkeep': 1.0}`, or
            `None` for none.

        per_member:
            The role whose members an entry of `params` holds one value for, by the name of the entry, such as
            `{'ethics': 'target'}`, or `None` for entries of one value. A function reads the value of one agent with
            `system.get_parameter(name, agent)`.

    Raises:
        ValidationError:
            The placement, the schedule, or the pick is unknown, both a birth probability and a rate are given, a
            function is not callable, or the schedule `'member'` has arrivals, raised by `prepare`.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.agents import BirthDeathInteraction
        >>> cells = Element('cells', values={'mass': 8.0}, n_members=1, space=LatticeSpace((3, 3)))
        >>> division = BirthDeathInteraction('division', target='cells', birth=1.0, split=('mass',))
        >>> trajectory = System(elements=[cells], interactions=[division], random_state=0, until=2).prepare().simulate()
        >>> trajectory.get_agents('cells', 2).values['mass'].tolist()
        [2.0, 2.0, 2.0, 2.0]
    """

    _reports: ClassVar[tuple[str, ...]] = ('births', 'deaths', 'arrivals')

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (UpdateLaw,)

    def _get_tags(self) -> Tags:
        """Return the tags of the rules of births and deaths.

        These rules change the membership of groups.
        """
        return self._get_variant_tags((UpdateLaw,), structure=frozenset({'variable membership'}))

    def _get_draws(self) -> bool:
        """Return whether the cycle draws.

        It draws by its order or pick, events of a chance below 1, rates, or free cells.
        """
        chances = (self.birth, self.death, self.cull)
        return (
            super()._get_draws()
            or any(callable(chance) or (chance is not None and 0 < chance < 1) for chance in chances)
            or self.rate is not None
            or self.arrival is not None
            or self.placement == 'neighbor'
        )

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        birth: Chance | None = None,
        death: Chance | None = None,
        rate: Chance | None = None,
        offspring: Count = 1,
        placement: Placement = 'here',
        inherit: Sequence[str] = (),
        split: Sequence[str] = (),
        mutate: Mutation | None = None,
        schedule: str = 'random-sequential',
        phase: str | None = None,
        group: Role | None = None,
        values: Values | None = None,
        keep: Chance | None = None,
        reset: Mapping[str, object] | None = None,
        replace: bool = False,
        renew: bool = False,
        cull: Chance | None = None,
        kin: Kinship | None = None,
        arrival: Arrival | None = None,
        pick: str = 'first',
        params: Mapping[str, object] | None = None,
        per_member: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(label, params=params, per_member=per_member)
        self.target = target
        self.birth = birth
        self.death = death
        self.rate = rate
        self.offspring = offspring
        self.placement = placement
        self.inherit = inherit
        self.split = split
        self.mutate = mutate
        self.schedule = schedule
        self.phase = phase
        self.group = group
        self.values = values
        self.keep = keep
        self.reset = reset
        self.replace = replace
        self.renew = renew
        self.cull = cull
        self.kin = kin
        self.arrival = arrival
        self.pick = pick

    def _check_variants(self) -> None:
        """Raise an error for an unknown placement, schedule, pick, or arrival schedule.

        The arrivals may not have a member schedule.
        """
        self._check_variant('placement', self.placement, PLACEMENTS, functions=True)
        self._check_variant('schedule', self.schedule, SCHEDULES)
        self._check_variant('pick', self.pick, PICKS)
        if self.schedule == 'member' and self.arrival is not None:
            error_msg = f'{self.label!r} runs member by member, so no agent brings arrivals. Give `arrival=None`.'
            raise ValidationError(error_msg)

    def _check_space(self, space: BaseSpace | None) -> None:
        """Raise an error for a placement in a neighbouring cell or node.

        The error is for a continuous space.
        """
        if self.placement == 'neighbor':
            self._check_grid('placement', self.placement, space, "placement='here', or a placement function")

    def _check(self) -> None:
        """Raise an error for an unknown placement, a doubled birth, or a bad function.

        Raises:
            ValidationError:
                The placement, the schedule, or the pick is unknown, both a birth probability and a rate are given,
                a value is neither a number nor a function, or the schedule `'member'` has arrivals.
        """
        super()._check()
        self._check_variants()
        if self.birth is not None and self.rate is not None:
            error_msg = f'{self.label!r} gives births by a probability and by a rate. Give one of them.'
            raise ValidationError(error_msg)
        numbers = {
            'birth': self.birth,
            'death': self.death,
            'rate': self.rate,
            'offspring': self.offspring,
            'keep': self.keep,
            'cull': self.cull,
            'arrival': self.arrival,
        }.items()
        for name, value in numbers:
            if value is not None and not callable(value) and not isinstance(value, int | float):
                error_msg = f'The {name} of {self.label!r} is {value!r}. Give a number or a function.'
                raise ValidationError(error_msg)
        for name, function in {'mutate': self.mutate, 'values': self.values, 'kin': self.kin}.items():
            if function is not None and not callable(function):
                error_msg = f'The {name} of {self.label!r} is {function!r}. Give a function, or None.'
                raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = self._get_birth_death_laws(context)

    @staticmethod
    def _evaluate(value: Chance | Count, agent: AgentViewProtocol, system: SystemViewProtocol) -> float:
        """Return a number, or the value of a function of an agent and the view.

        The view is the system view, and the value is returned as a float.
        """
        return float(value(agent, system) if callable(value) else value)

    def _happens(self, chance: Chance | None, agent: AgentViewProtocol, system: SystemViewProtocol) -> bool:
        """Return whether an event of a probability happens to an agent in this step."""
        if chance is None:
            return False
        probability = self._evaluate(chance, agent, system)
        return probability >= 1.0 or (probability > 0.0 and system.random_state.random() < probability)

    def _count_births(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> int:
        """Return the number of births of a parent in this step."""
        if self.rate is not None:
            return int(system.random_state.poisson(self._evaluate(self.rate, agent, system)))
        return int(self._happens(self.birth, agent, system))

    def _get_places(
        self,
        agent: AgentViewProtocol,
        count: int,
        occupied: set[object],
        system: SystemViewProtocol,
    ) -> list[object]:
        """Return the locations of the new agents of a parent, fewer when places run out."""
        if callable(self.placement):
            places = [self.placement(agent, system) for _ in range(count)]
            return [place for place in places if place is not None]
        if self.placement == 'here':
            return [agent.location] * count
        free = [cell for cell in agent.get_neighbor_cells() if cell not in occupied]
        chosen = [free[int(index)] for index in system.random_state.permutation(len(free))[:count]]
        occupied.update(chosen)
        return chosen

    def _get_values(self, agent: AgentViewProtocol | None, system: SystemViewProtocol) -> dict[str, object]:
        """Return the inherited and given values of a new agent.

        The agent is the agent of a parent, or an arrival.
        """
        values: dict[str, object] = {} if agent is None else {name: getattr(agent, name) for name in self.inherit}
        if self.values is not None:
            values.update(self.values(agent, system))
        return values

    def _create(
        self,
        agent: AgentViewProtocol | None,
        place: object,
        values: dict[str, object],
        system: SystemViewProtocol,
    ) -> None:
        """Create a new agent with mutated values at a place in the group of the cycle.

        The place is `None` for a random one.
        """
        if self.mutate is not None:
            values = self.mutate(values, system)
        if self.group is not None:
            system.create(self._get_role('group'), place, **values)
        elif agent is not None:
            agent.create(None, place, **values)
        else:
            system.create(self._get_role('target'), place, **values)

    def _bear(self, agent: AgentViewProtocol, places: list[object], system: SystemViewProtocol) -> None:
        """Create the new agents of a parent at their places.

        Their values are inherited, given, split, and mutated.
        """
        kept = 1 / (len(places) + 1) if self.keep is None else self._evaluate(self.keep, agent, system)
        totals = {name: float(getattr(agent, name)) for name in self.split}
        for name, amount in totals.items():
            setattr(agent, name, amount * kept)
        shares = {name: (amount - amount * kept) / max(len(places), 1) for name, amount in totals.items()}
        for place in places:
            values = self._get_values(agent, system)
            values.update(shares)
            self._create(agent, place, values, system)

    def _renew(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Give an agent that dies the values of an offspring of its own, in place."""
        values = self._get_values(agent, system)
        if self.mutate is not None:
            values = self.mutate(values, system)
        for name, value in values.items():
            setattr(agent, name, value)

    def _remove_kin(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Remove the first or a random kin of an agent from the group of the cycle.

        It removes a member of the group that is kin of the agent, if there is one.
        """
        kin = self.kin
        group = self._get_role('target' if self.group is None else 'group')
        members = (item for item in system.get_agents(group) if item.alive and (kin is None or kin(agent, item)))
        if self.pick == 'random':
            candidates = list(members)
            if candidates:
                candidates[int(system.random_state.integers(len(candidates)))].remove()
            return
        member = next(members, None)
        if member is not None:
            member.remove()

    def _die(self, agent: AgentViewProtocol, occupied: set[object], system: SystemViewProtocol) -> None:
        """Renew an agent in place, or remove it and free its cell."""
        if self.renew:
            self._renew(agent, system)
            return
        occupied.discard(agent.location_key)
        agent.remove()

    def _act(self, agent: AgentViewProtocol, occupied: set[object], system: SystemViewProtocol) -> tuple[int, int]:
        """Let an agent die, or give birth and remove kin.

        It returns its numbers of new agents and deaths.
        """
        if self._happens(self.death, agent, system):
            self._die(agent, occupied, system)
            return 0, 1
        born, died = self._give_birth(agent, occupied, system)
        if self._happens(self.cull, agent, system):
            self._remove_kin(agent, system)
        return born, died

    def _give_birth(
        self,
        agent: AgentViewProtocol,
        occupied: set[object],
        system: SystemViewProtocol,
    ) -> tuple[int, int]:
        """Let an agent give birth.

        It returns its number of new agents and whether it was replaced.
        """
        born = 0
        events = self._count_births(agent, system)
        if events > 0:
            births = events * int(self._evaluate(self.offspring, agent, system))
            places = self._get_places(agent, births, occupied, system) if births else []
            if places or self.split:
                self._bear(agent, places, system)
            born = len(places)
            for name, value in (self.reset or {}).items():
                setattr(agent, name, value)
            if self.replace:
                occupied.discard(agent.location_key)
                agent.remove()
                return born, 1
        return born, 0

    def _arrive(self, system: SystemViewProtocol) -> int:
        """Create the agents that arrive without a parent in this step.

        It returns their number.
        """
        if self.arrival is None:
            return 0
        mean = self.arrival(system) if callable(self.arrival) else self.arrival
        count = int(system.random_state.poisson(float(mean)))
        for _ in range(count):
            place = self.placement(None, system) if callable(self.placement) else None
            self._create(None, place, self._get_values(None, system), system)
        return count

    def _live_member(self, agent: AgentViewProtocol, system: SystemViewProtocol) -> None:
        """Run the process of one agent in its own activation."""
        if not agent.alive:
            return
        neighbor = self.placement == 'neighbor'
        occupied = {other.location_key for other in system.get_agents(self._get_role('target'))} if neighbor else set()
        self._act(agent, occupied, system)

    def _live(self, system: SystemViewProtocol) -> None:
        """Remove or renew the dying agents and create the offspring of the bearing ones.

        It follows the schedule, and creates the offspring of those that give birth.
        """
        agents = system.get_agents(self._get_role('target'))
        occupied = {agent.location_key for agent in agents} if self.placement == 'neighbor' else set()
        births = deaths = 0
        order = (
            system.random_state.permutation(len(agents)) if self.schedule == 'random-sequential' else range(len(agents))
        )
        for index in order:
            agent = agents[int(index)]
            if not agent.alive:
                continue
            born, died = self._act(agent, occupied, system)
            births, deaths = births + born, deaths + died
        system.report('births', births)
        system.report('deaths', deaths)
        system.report('arrivals', self._arrive(system))

    def _get_birth_death_laws(self, namespace: SimpleNamespace) -> list[BaseLaw]:
        """Return the rule of the process.

        Args:
            namespace:
                The namespace of the symbols the laws can use.

        Returns:
            laws:
                The rule that removes and creates agents every step.
        """
        if self.schedule == 'member':
            return [UpdateLaw(self._get_member(namespace, 'target'), self._live_member, phase=self.phase)]
        return [UpdateLaw(namespace, self._live, phase=self.phase)]
