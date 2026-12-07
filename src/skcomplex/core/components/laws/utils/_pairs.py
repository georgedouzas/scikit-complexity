"""Define the pairs of agents that rules act on."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np

from ....errors import ValidationError
from ....types import Preference, check_random_state
from ...types import AgentViewProtocol, Feasibility, Pairing

PAIRINGS = ('random', 'partners')
CHOICES = ('uniform', 'score', 'nearest', 'all')
FALLBACKS = (None, 'nearest')


@dataclass(frozen=True)
class _Partners:
    """The settings of a choice of partners, which only the pairs read."""

    candidates: str | float
    choice: str
    fallback: str | None
    capacity: str | float | None
    score: Preference | None


def _check_partners(partners: _Partners) -> None:
    """Raise an error for invalid settings of partners."""
    if partners.choice not in CHOICES:
        error_msg = f'Unknown choice {partners.choice!r} of partners. Use one of {CHOICES}.'
        raise ValidationError(error_msg)
    if partners.fallback not in FALLBACKS:
        error_msg = f'Unknown fallback {partners.fallback!r} of partners. Use one of {FALLBACKS}.'
        raise ValidationError(error_msg)
    candidates = partners.candidates
    if not isinstance(candidates, str) and (isinstance(candidates, bool) or not candidates > 0):
        error_msg = f'The candidates are within the distance {candidates!r}. Give a positive distance.'
        raise ValidationError(error_msg)
    capacity = partners.capacity
    if capacity is not None and not isinstance(capacity, str) and (isinstance(capacity, bool) or not capacity >= 1):
        error_msg = f'The capacity of partners is {capacity!r}. Give a number of at least 1, a state, or None.'
        raise ValidationError(error_msg)
    if (partners.choice == 'score') != callable(partners.score):
        error_msg = (
            f'The choice {partners.choice!r} of partners has the score {partners.score!r}. Give the choice `score` a '
            'function of the agent and the candidate, and any other choice no score.'
        )
        raise ValidationError(error_msg)


def _get_capacity(capacity: object) -> int:
    """Return the capacity of random pairs or of a function, 1 when it is `None`."""
    if capacity is None:
        return 1
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
        error_msg = f'The capacity of pairs must be a positive whole number, but it is {capacity!r}.'
        raise ValidationError(error_msg)
    return capacity


def _read_state(agent: AgentViewProtocol, name: str, setting: str) -> float:
    """Return the value of a state that a setting of a selection of partners names."""
    if not hasattr(agent, name):
        error_msg = (
            f'The partners read the {setting} from the state {name!r}, which the agents of {agent.group!r} do not '
            'have. Declare the state on their element, or give a number.'
        )
        raise ValidationError(error_msg)
    return float(getattr(agent, name))


def _get_room(settings: _Partners, agent: AgentViewProtocol) -> float:
    """Return the largest number of pairs of an agent by the capacity of a selection."""
    if settings.capacity is None:
        return np.inf
    if not isinstance(settings.capacity, str):
        return float(settings.capacity)
    return _read_state(agent, settings.capacity, 'capacity')


def _has_room(settings: _Partners, agent: AgentViewProtocol, taken: dict[int, int]) -> bool:
    """Return whether an agent holds fewer pairs of the step than its capacity."""
    return taken.get(agent.id, 0) < _get_room(settings, agent)


def _is_free(
    settings: _Partners,
    agent: AgentViewProtocol,
    target: AgentViewProtocol,
    taken: dict[int, int],
    feasible: Feasibility | None,
) -> bool:
    """Return whether a target has room and the feasibility admits it for an agent."""
    return _has_room(settings, target, taken) and (feasible is None or feasible(agent, target))


def _locate(targets: Sequence[AgentViewProtocol]) -> dict[object, list[AgentViewProtocol]]:
    """Return the agents by the key of the cell or node they stand in."""
    located: dict[object, list[AgentViewProtocol]] = {}
    for target in targets:
        located.setdefault(target.location_key, []).append(target)
    return located


def _get_candidates(
    settings: _Partners,
    agent: AgentViewProtocol,
    targets: Sequence[AgentViewProtocol],
    located: dict[object, list[AgentViewProtocol]],
) -> list[AgentViewProtocol]:
    """Return the agents an agent considers, by the candidates of a selection."""
    if settings.candidates == 'all':
        return [target for target in targets if target is not agent]
    if settings.candidates == 'local':
        around = {agent.location_key, *agent.get_neighbor_cells()}
        return [target for target in targets if target is not agent and target.location_key in around]
    if settings.candidates in ('cell', 'neighbors'):
        keys = [agent.location_key] if settings.candidates == 'cell' else agent.get_neighbor_cells()
        return [target for key in keys for target in located.get(key, []) if target is not agent]
    radius = settings.candidates
    if isinstance(radius, str):
        radius = _read_state(agent, radius, 'radius')
    return [target for target in targets if target is not agent and agent.get_distance_to(target) <= radius]


def _choose(
    settings: _Partners,
    agent: AgentViewProtocol,
    free: list[AgentViewProtocol],
    rng: np.random.Generator,
) -> list[AgentViewProtocol]:
    """Return the partners an agent picks among its candidates with room."""
    if settings.choice == 'all':
        return free
    if settings.choice == 'uniform':
        return [free[int(rng.integers(len(free)))]]
    if settings.choice == 'nearest':
        return [min(free, key=agent.get_distance_to)]
    if settings.score is None:
        error_msg = "Partners with choice='score' need a score. Give a function of the agent and the candidate."
        raise ValidationError(error_msg)
    scores = np.asarray([float(settings.score(agent, target)) for target in free], dtype=float)
    best = np.flatnonzero(scores == scores.max())
    return [free[int(best[int(rng.integers(len(best)))])]]


def _get_free(
    settings: _Partners,
    agent: AgentViewProtocol,
    right: Sequence[AgentViewProtocol],
    located: dict[object, list[AgentViewProtocol]],
    taken: dict[int, int],
    *,
    feasible: Feasibility | None,
) -> list[AgentViewProtocol]:
    """Return the feasible candidates of an agent with room.

    Without any, it returns the nearest such agent under the fallback.
    """
    candidates = _get_candidates(settings, agent, right, located)
    free = [item for item in candidates if _is_free(settings, agent, item, taken, feasible)]
    if free or settings.fallback != 'nearest':
        return free
    others = [item for item in right if item is not agent and _is_free(settings, agent, item, taken, feasible)]
    return [min(others, key=agent.get_distance_to)] if others else []


def _get_partners(
    settings: _Partners,
    left: Sequence[AgentViewProtocol],
    right: Sequence[AgentViewProtocol],
    rng: np.random.Generator,
    feasible: Feasibility | None,
) -> Iterator[tuple[AgentViewProtocol, AgentViewProtocol]]:
    """Yield the pairs of every agent of one side with the partners it picks."""
    within = left is right
    order = range(len(left)) if settings.capacity is None and feasible is None else rng.permutation(len(left))
    located = _locate(right) if settings.candidates in ('cell', 'neighbors') else {}
    taken: dict[int, int] = {}
    for index in order:
        agent = left[int(index)]
        if within and not _has_room(settings, agent, taken):
            continue
        free = _get_free(settings, agent, right, located, taken, feasible=feasible)
        for target in _choose(settings, agent, free, rng) if free else []:
            if within and not _has_room(settings, agent, taken):
                break
            taken[target.id] = taken.get(target.id, 0) + 1
            if within:
                taken[agent.id] = taken.get(agent.id, 0) + 1
            yield agent, target


def _get_disjoint_pairs(
    left: Sequence[AgentViewProtocol],
    right: Sequence[AgentViewProtocol],
    rng: np.random.Generator,
) -> list[tuple[AgentViewProtocol, AgentViewProtocol]]:
    """Return disjoint random pairs within one group or across two groups."""
    first = [left[int(index)] for index in rng.permutation(len(left))]
    if left is right:
        return list(zip(first[::2], first[1::2], strict=False))
    second = [right[int(index)] for index in rng.permutation(len(right))]
    return list(zip(first, second, strict=False))


def _get_random_pairs(
    left: Sequence[AgentViewProtocol],
    right: Sequence[AgentViewProtocol],
    rng: np.random.Generator,
    capacity: int,
) -> list[tuple[AgentViewProtocol, AgentViewProtocol]]:
    """Return pairs drawn uniformly at random.

    Each member is in at most `capacity` pairs and never paired with itself.
    """
    found: list[tuple[AgentViewProtocol, AgentViewProtocol]] = []
    seen: set[tuple[int, int]] = set()
    if left is right:
        for _ in range(capacity):
            order = rng.permutation(len(left))
            for first, second in zip(order[::2], order[1::2], strict=False):
                key = (min(first, second), max(first, second))
                if key not in seen:
                    seen.add(key)
                    found.append((left[first], right[second]))
        return found
    firsts = rng.permutation(np.repeat(np.arange(len(left)), capacity))
    seconds = rng.permutation(np.repeat(np.arange(len(right)), capacity))
    for first, second in zip(firsts, seconds, strict=False):
        if (first, second) not in seen:
            seen.add((first, second))
            found.append((left[first], right[second]))
    return found


def pairs(
    left: Sequence[AgentViewProtocol],
    right: Sequence[AgentViewProtocol] | None,
    random_state: int | np.random.Generator | None,
    pairing: str | Pairing = 'random',
    *,
    capacity: str | float | None = None,
    candidates: str | float = 'all',
    choice: str = 'uniform',
    fallback: str | None = None,
    score: Preference | None = None,
    feasible: Feasibility | None = None,
) -> Iterator[tuple[AgentViewProtocol, AgentViewProtocol]]:
    """Pair the agents of one or two groups, inside a rule.

    By default the agents pair uniformly at random, such as 2 pairs for 3 buyers and 2 sellers. The pairing
    `'partners'` lets every agent pick partners among its `candidates`, within reach, by score, or among neighbours,
    such as `pairs(people, restaurants, system.random_state, 'partners', candidates='reach', fallback='nearest')` for
    people who eat at a restaurant within their reach, or at the nearest one when none is. Any other pairing, such as a
    stable matching or an auction, is a function `pairing(left, right, random_state, capacity)` that returns the pairs.
    With `feasible`, the pairs come one at a time in a random order of agents, so a rule can settle each pair before
    the next one is checked. It matches workers with firms, buyers with sellers, birds with mates, and players with
    opponents.

    Read more in the user guide, under Agents.

    Args:
        left:
            The agents of the first group, as a rule reads them with `system.get_agents(path)`.

        right:
            The agents of the second group, or `None` for pairs within the first.

        random_state:
            The seed or the generator of the random pairs, such as `system.random_state`, or `None` for fresh entropy.

        pairing:
            The pairing, `'random'` for uniform random pairs, `'partners'` for partners every agent picks, or a
            function of both groups that returns their pairs.

        capacity:
            The largest number of pairs of every member. For random pairs and a function it is a positive whole
            number, or `None` for 1. For partners it is a number, the name of a state of the agent that holds it, or
            `None` for no limit, and with a capacity the agents act in random order, since the first to act take the
            room.

        candidates:
            The agents an agent considers as partners, `'all'`, `'neighbors'` for those in the cells or nodes around
            it, `'cell'` for those in its cell or node, `'local'` for both, a distance, or the name of a state of the
            agent that holds the distance.

        choice:
            How an agent picks among its candidates with room, `'uniform'`, `'score'` for the largest `score` with
            ties broken at random, `'nearest'`, or `'all'` for every candidate.

        fallback:
            The partner of an agent without candidates, `'nearest'` for the nearest agent with room, or `None` for no
            partner.

        score:
            The function `score(agent, candidate)` that the choice `'score'` reads, higher for preferred candidates,
            or `None`.

        feasible:
            The function `feasible(agent, candidate)` that says whether an agent can pair with a candidate now, or
            `None`. It needs the pairing `'partners'`.

    Returns:
        pairs:
            The pairs of agents, the first of every pair from the first group.

    Raises:
        ValidationError:
            The pairing is unknown, the capacity is invalid, a setting of the partners is invalid, given to another
            pairing, or names a state the agents do not have, or `feasible` comes without the pairing `'partners'`.

    See Also:
        transfer: Moves a quantity between the two agents of a pair.

    Examples:
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from skcomplex.core.components.laws.utils import pairs
        >>> buyers, sellers = [SimpleNamespace(id=k) for k in range(3)], [SimpleNamespace(id=k) for k in range(3, 5)]
        >>> len(list(pairs(buyers, sellers, np.random.default_rng(0))))
        2
    """
    if pairing not in PAIRINGS and not callable(pairing):
        error_msg = f'Unknown pairing {pairing!r}. Use one of {PAIRINGS}, or a function of both groups.'
        raise ValidationError(error_msg)
    rng = check_random_state(random_state)
    right = left if right is None else right
    partners = _Partners(candidates, choice, fallback, capacity, score)
    if pairing != 'partners':
        if (candidates, choice, fallback, score) != ('all', 'uniform', None, None):
            error_msg = (
                f'The pairing {pairing!r} takes no candidates, choice, fallback, or score. Use the pairing '
                "'partners' to choose partners."
            )
            raise ValidationError(error_msg)
        if feasible is not None:
            error_msg = f"Pairs with `feasible` need the pairing 'partners', but it is {pairing!r}."
            raise ValidationError(error_msg)
        size = _get_capacity(capacity)
        if pairing == 'random':
            return iter(_get_random_pairs(left, right, rng, size))
        function = cast(Pairing, pairing)
        return iter(cast(list[tuple[AgentViewProtocol, AgentViewProtocol]], function(left, right, rng, size)))
    _check_partners(partners)
    if feasible is not None:
        return _get_partners(partners, left, right, rng, feasible)
    if (candidates, choice, capacity, fallback) == ('all', 'uniform', 1, None):
        return iter(_get_disjoint_pairs(left, right, rng))
    return iter(list(_get_partners(partners, left, right, rng, None)))
