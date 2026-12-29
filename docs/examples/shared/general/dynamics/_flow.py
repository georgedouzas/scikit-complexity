"""Define the interaction that moves amounts between the stocks of an element."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping
from types import SimpleNamespace

from sage.all__sagemath_symbolics import SR

from shared.general.dynamics.types import FlowTable
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import Interaction
from skcomplex.types import Role


class FlowInteraction(Interaction):
    """An interaction that moves amounts between the stocks of an element.

    Every flow `f` takes `f` from the stock it leaves and gives `f` to the stock it enters, as the rate law
    `DynamicLaw(target={leaves: -1, enters: +1}, rate=f, label=name)`, so the total of the stocks is kept and the
    trajectory records `f` as `<element>.<name>`. A flow from outside the system enters a stock and leaves none, and a
    flow out of the system leaves a stock and enters none. An amount is a function of the view of the interaction,
    which reads a value of the element by path, the time as `'time'`, and every entry of `constants` by name.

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
            for a flow out of the system, and its amount per unit of time as a function of the view or a number, by
            the name of the flow, such as `{'births': (None, 'n', lambda s: s.get_value('b') * s.get_value('town.n'))}`,
            or `None`.

        constants:
            The model constants its functions read as `s.get_value('<name>')`, by name, such as `{'k': 0.5}`, or
            `None`. A system lists them as `<label>__<name>`.

    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        flows: FlowTable | None = None,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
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
                The view of the interaction.
        """
        super()._prepare(context)
        laws: list[DynamicLaw] = []
        for name, (leaves, enters, amount) in (self.flows or {}).items():
            value = SR(amount(context) if callable(amount) else amount)
            signs = {leaves: -1, enters: 1}
            stocks = {
                context.get_value(f'{self.target}.{stock}'): sign for stock, sign in signs.items() if stock is not None
            }
            laws.append(DynamicLaw(target=stocks, rate=value, label=name))
        self.laws_ = laws
