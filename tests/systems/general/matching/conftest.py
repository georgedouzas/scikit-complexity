"""Share the participant element and the clearing of the tests of the matching interactions."""

from collections.abc import Callable, Mapping

import numpy as np
import pytest

from skcomplex.core.components.elements import Element
from skcomplex.core.components.types import Pairing, SystemViewProtocol
from skcomplex.core.engine.solvers import AgentView
from skcomplex.core.systems import System
from skcomplex.systems.general.matching import MatchingInteraction

type Clearing = Callable[..., list[tuple[float, float, float, float, float]]]


class ParticipantView(AgentView):
    """View of a participant of a matching, with its states as attributes."""

    reserve: float
    quantity: float
    cap: float
    partner: float
    money: float
    goods: float
    value: float


class ParticipantElement(Element):
    """Participant of a matching with a reserve, a quantity, a cap, a partner, holdings, and a value."""

    def __init__(
        self,
        label: str,
        *,
        reserve: object = 0.0,
        quantity: object = 1.0,
        cap: object = np.inf,
        partner: object = -1.0,
        money: object = 0.0,
        goods: object = 0.0,
        value: object = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.reserve = reserve
        self.quantity = quantity
        self.cap = cap
        self.partner = partner
        self.money = money
        self.goods = goods
        self.value = value

    @classmethod
    def _get_view(cls) -> type[ParticipantView]:
        """Return the view of the participants, which types their states."""
        return ParticipantView


def _clear(
    rule: str | Pairing,
    requesters: Mapping[str, object],
    providers: Mapping[str, object],
    steps: int = 1,
    rule_params: Mapping[str, object] | None = None,
) -> list[tuple[float, float, float, float, float]]:
    """Return the reserves of both sides, the provider's value, the quantity, and the price of every match of a run."""
    records: list[tuple[float, float, float, float, float]] = []

    def record(
        *,
        requester: object,
        provider: object,
        quantity: float,
        value: float,
        system: SystemViewProtocol,
    ) -> None:
        """Record the reserves of both sides, the provider's value, the quantity, and the price of a match."""
        del system
        if not isinstance(requester, ParticipantView) or not isinstance(provider, ParticipantView):
            return
        records.append((requester.reserve, provider.reserve, provider.value, quantity, value))

    sizes = [len(np.atleast_1d(np.asarray(values['reserve']))) for values in (providers, requesters)]
    system = System(
        elements=[
            ParticipantElement('providers', n_members=sizes[0], **providers),
            ParticipantElement('requesters', n_members=sizes[1], **requesters),
        ],
        interactions=[
            MatchingInteraction(
                'matching',
                requesters='requesters',
                providers='providers',
                rule=rule,
                rule_params=rule_params,
                on_match=record,
            ),
        ],
        random_state=0,
    )
    system.prepare().simulate(horizon=steps)
    return records


@pytest.fixture
def clear() -> Clearing:
    """Return the function that runs a matching of providers created first and requesters created second."""
    return _clear
