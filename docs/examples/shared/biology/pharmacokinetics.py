"""Pharmacokinetics shared by the biology packages.

It covers the input of drugs in schedules of infusions.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace

from sage.all__sagemath_symbolics import Expression

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, RateLaw
from skcomplex.components.laws.utils import pulse_train
from skcomplex.errors import ValidationError
from skcomplex.types import Role


class DosingInteraction(Interaction):
    """Input of a drug into a state of a target at the rate `dose`.

    The drug enters constantly or in a schedule of infusions.

    Without a period the drug enters at the constant rate `dose`. With a period it enters at the rate `dose` for `width`
    time units every `period` from `start`, `n_pulses` times or without end. The dose is a function of the namespace,
    which reads the values of the target and `params`, or a number.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose drug state the dose raises.

        state:
            The name of the state of the target that holds the drug.

        dose:
            A function of the namespace that returns the rate of the input during an infusion, or a number.

        period:
            The time between the starts of infusions, or `None` for a constant input.

        width:
            The duration of every infusion.

        start:
            The time of the first infusion.

        n_pulses:
            The number of infusions, or `None` for a schedule that never ends.

        params:
            The model parameters by name that the dose reads as `s.<name>`, or `None`.

    Raises:
        ValidationError:
            The state is not a name, the dose is neither a function nor a number, or the schedule is not positive.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        dose: Callable[[SimpleNamespace], object] | float = 1.0,
        period: float | None = None,
        width: float = 1.0,
        start: float = 0.0,
        n_pulses: int | None = None,
        params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, params=params)
        self.target = target
        self.state = state
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start
        self.n_pulses = n_pulses

    def _check(self) -> None:
        """Raise an error for a state, a dose, or a schedule the input cannot take.

        Raises:
            ValidationError:
                The state is not a name, the dose is neither a function nor a number, or the schedule is not positive.
        """
        super()._check()
        if not (callable(self.dose) or isinstance(self.dose, int | float)):
            error_msg = f'The dose of {self.label!r} is {self.dose!r}. Give a function of the namespace or a number.'
            raise ValidationError(error_msg)
        if self.period is not None and not (self.period > 0 and self.width > 0):
            error_msg = (
                f'The schedule of {self.label!r} has the period {self.period!r} and the width {self.width!r}. Give '
                'both above 0.'
            )
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of a binding.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=getattr(context.target, self.state), rate=self._get_rate(context)),
        ]

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the dose, times the schedule of infusions when the input has a period.

        Args:
            namespace:
                The namespace of the interaction, with the namespace of the target and the time `t`.

        Returns:
            rate:
                The rate of the input.
        """
        dose = self.dose(namespace) if callable(self.dose) else self.dose
        if self.period is None:
            constant: Expression = dose
            return constant
        schedule: Expression = dose * pulse_train(
            namespace.t,
            self.period,
            self.width,
            start=self.start,
            n_pulses=self.n_pulses,
        )
        return schedule


__all__: list[str] = [
    'DosingInteraction',
]
