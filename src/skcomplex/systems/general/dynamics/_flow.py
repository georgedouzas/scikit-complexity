"""Define the interaction that moves amounts between the stocks of an element."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from types import SimpleNamespace
from typing import ClassVar

from sage.all__sagemath_symbolics import SR

from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.errors import ValidationError
from ....core.types import Role
from .types import FlowTable


class FlowInteraction(Interaction):
    """An interaction that moves amounts between the stocks of an element.

    Every flow `f` takes `f` from the stock it leaves and gives `f` to the stock it enters, as the rate law
    `RateLaw({leaves: -1, enters: +1}, f, label=name)`, so the total of the stocks is kept and the trajectory records
    `f` as `<element>.<name>`. A flow from outside the system enters a stock and leaves none, and a flow out of the
    system leaves a stock and enters none. An amount is a function of the namespace whose `target` holds the values of
    the element, whose `t` holds the time, and which holds every entry of `params` by name.

    Unlike `EquationInteraction`, which gives every state its rate, it changes two stocks by one amount, so what leaves
    one enters the other. Choose it when amounts move between stocks, as in system dynamics.

    It appears in many fields. Water drains from a bathtub, people adopt a product in a diffusion of innovations, and
    capital depreciates in an economy.

    Args:
        label:
            The label of the interaction, unique among the components of its system, such as `'flows'`.

        target:
            The path of the element that holds the stocks.

        flows:
            The stock every flow leaves, or `None` for a flow from outside the system, the stock it enters, or `None`
            for a flow out of the system, and its amount per unit of time as a function of the namespace or a number,
            by the name of the flow, such as `{'births': (None, 'n', lambda s: s.b * s.target.n)}`, or `None`.

        params:
            The model parameters its functions read as `s.<name>`, by name, such as `{'k': 0.5}`, or `None`. A system
            lists them as `<label>__<name>`.

        per_member:
            The role whose members an entry of `params` holds one value for, by the name of the entry, such as
            `{'k': 'target'}`, or `None` for entries of one value. A function reads the value of its own member as
            `s.<name>`.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.dynamics import FlowInteraction
        >>> drain = FlowInteraction(
        ...     'flows',
        ...     target='tub',
        ...     flows={'drain': ('water', None, lambda s: s.k * s.target.water)},
        ...     params={'k': 0.5},
        ... )
        >>> system = System(elements=[Element('tub', values={'water': 10.0})], interactions=[drain])
        >>> trajectory = system.prepare().simulate(horizon=np.arange(2) * 2.0)
        >>> [round(float(value), 4) for value in trajectory.get_values('tub.drain')]
        [5.0, 1.8394]
    """

    _law_classes: ClassVar[tuple[type[BaseLaw], ...]] = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        flows: FlowTable | None = None,
        params: Mapping[str, object] | None = None,
        per_member: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(label, params=params, per_member=per_member)
        self.target = target
        self.flows = flows

    def _check(self) -> None:
        """Raise an error for a flow the interaction cannot take.

        Raises:
            ValidationError:
                A flow neither leaves nor enters a stock.
        """
        super()._check()
        for name, (leaves, enters, _) in (self.flows or {}).items():
            if leaves is None and enters is None:
                error_msg = f'The flow {name!r} of {self.label!r} neither leaves nor enters a stock. Give one or both.'
                raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate law of every flow, which maps its stocks to signs.

        Args:
            context:
                The namespace of the element.
        """
        super()._prepare(context)
        laws: list[BaseLaw] = []
        for name, (leaves, enters, amount) in (self.flows or {}).items():
            value = SR(amount(context) if callable(amount) else amount)
            signs = {leaves: -1, enters: 1}
            stocks = {getattr(context.target, stock): sign for stock, sign in signs.items() if stock is not None}
            laws.append(RateLaw(stocks, value, label=name))
        self.laws_ = laws
