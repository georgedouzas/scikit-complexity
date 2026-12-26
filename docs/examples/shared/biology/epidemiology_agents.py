"""The parts that the gallery scripts of epidemics among walking agents share.

They are the views of the agents, their initial health, the rules that run on every agent, and the count of the steps
an agent has held its health.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

import numpy as np

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol


@runtime_checkable
class PersonView(AgentViewProtocol, Protocol):
    """View of a person, with its state as an attribute.

    The rules of `PersonElement` read it with a checked type.
    """

    health: float


@runtime_checkable
class WalkerView(AgentViewProtocol, Protocol):
    """View of a walker, with its state as an attribute.

    The rules of `WalkerElement` read it with a checked type.
    """

    health: float


type HealthView = PersonView | WalkerView


def get_initial_health(size: int, sick: int, rng: np.random.Generator, value: float) -> np.ndarray:
    """Return the health of a group with a number of randomly chosen sick members."""
    health = np.zeros(size)
    health[rng.choice(size, size=sick, replace=False)] = value
    return health


def get_rule(
    label: str,
    group: str,
    rule: Callable[..., None],
    constants: Mapping[str, object] | None = None,
) -> Interaction:
    """Return the interaction that runs a rule on every member of a group, in its activation."""
    return Interaction(
        label,
        roles={'target': group},
        laws=lambda s: [DynamicLaw(target=s.target, update=rule)],
        constants=constants,
    )


def count_held(agent: HealthView, system: SystemViewProtocol, key: str) -> int:
    """Return the number of whole steps an agent has held its health, counted in the storage under a key."""
    value = float(agent.health)
    record = system.storage.get(f'{key}.{agent.id}')
    held = record[1] + 1 if isinstance(record, tuple) and record[0] == value else 0
    system.storage[f'{key}.{agent.id}'] = (value, held)
    return held
