"""The parts that several oncology therapy scripts share.

They are the tumour, immune, and normal cells under a drug of de Pillis and Radunskaya with their kinetics, and the
relay of PSA thresholds that switches an intermittent hormone therapy on and off.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import SR, exp, oo
from sage.sets.real_set import RealSet

from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction
from skcomplex.types import Role


class TumourImmuneChemotherapyElement(Element):
    """Immune, tumour, and normal cells that compete and that a drug kills.

    The model follows de Pillis and Radunskaya.

    The immune cells follow `dE/dt = s + rho E A / (alpha + A) - d1 E - c1 E A - a1 (1 - exp(-U)) E`, the tumour
    `dA/dt = r1 A (1 - b1 A) - c2 E A - c3 N A - a2 (1 - exp(-U)) A`, the normal cells
    `dN/dt = r2 N (1 - b2 N) - c4 N A - a3 (1 - exp(-U)) N`, and the drug `dU/dt = u - k U` under a constant infusion
    `u`.

    Args:
        label:
            The label of the patient.

        E:
            The initial immune cells.

        A:
            The initial tumour cells.

        N:
            The initial normal cells.

        U:
            The initial drug concentration.

        u:
            The constant infusion rate of the drug.
    """

    def __init__(
        self,
        label: str,
        *,
        E: Annotated[float, RealSet.closed_open(0, oo)] = 0.15,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 0.25,
        N: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        U: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        u: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.E = E
        self.A = A
        self.N = N
        self.U = U
        self.u = u


class TumourImmuneChemotherapyInteraction(Interaction):
    """The balances of the immune, tumour, and normal cells and of the drug.

    The laws read the values of the target, a `TumourImmuneChemotherapyElement`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element whose values the laws change.

        s:
            The influx of immune cells.

        rho:
            The immune response rate.

        alpha:
            The immune threshold.

        c1:
            The rate at which the tumour inactivates immune cells.

        c2:
            The rate at which immune cells kill the tumour.

        c3:
            The rate at which normal cells compete with the tumour.

        c4:
            The rate at which the tumour competes with normal cells.

        d1:
            The death rate of immune cells.

        r1:
            The growth rate of the tumour.

        r2:
            The growth rate of normal cells.

        b1:
            The reciprocal carrying capacity of the tumour.

        b2:
            The reciprocal carrying capacity of normal cells.

        a1:
            The fraction of immune cells the drug kills.

        a2:
            The fraction of tumour cells the drug kills.

        a3:
            The fraction of normal cells the drug kills.

        k:
            The decay rate of the drug, `dU` in the book.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        s: Annotated[float, RealSet.closed_open(0, oo)] = 0.33,
        rho: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.3,
        c1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        c2: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        c3: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        c4: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        d1: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        r1: Annotated[float, RealSet.closed_open(0, oo)] = 1.5,
        r2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        b1: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        b2: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        a1: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        a2: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        a3: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.s = s
        self.rho = rho
        self.alpha = alpha
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.c4 = c4
        self.d1 = d1
        self.r1 = r1
        self.r2 = r2
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the balances of the immune, tumour, and normal cells and of the drug.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        E, A, N, U = (context.get_value(f'{self.target}.{name}') for name in 'EANU')

        kill = 1 - exp(-U)
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                target=E,
                rate=context.get_value('s')
                + context.get_value('rho') * E * A / (context.get_value('alpha') + A)
                - context.get_value('d1') * E
                - context.get_value('c1') * E * A
                - context.get_value('a1') * kill * E,
            ),
            DynamicLaw(
                target=A,
                rate=context.get_value('r1') * A * (1 - context.get_value('b1') * A)
                - context.get_value('c2') * E * A
                - context.get_value('c3') * N * A
                - context.get_value('a2') * kill * A,
            ),
            DynamicLaw(
                target=N,
                rate=context.get_value('r2') * N * (1 - context.get_value('b2') * N)
                - context.get_value('c4') * N * A
                - context.get_value('a3') * kill * N,
            ),
            DynamicLaw(target=U, rate=context.get_value(f'{self.target}.u') - context.get_value('k') * U),
        ]


class TherapySwitchInteraction(Interaction):
    """Switch of the therapy state of a tumour when a signal crosses a threshold.

    The switch sets the state to a value when the signal crosses in a direction.

    A pair of switches, one that sets the therapy to 1 when the signal rises through a high threshold and one that
    sets it to 0 when the signal falls through a low one, is the relay with hysteresis of intermittent therapy. Every
    switch is an event labelled by the interaction.

    Args:
        label:
            The label of the interaction and of its events.

        target:
            The path of the tumour.

        signal:
            A function of the namespace that returns the signal, such as the PSA of the tumour.

        threshold:
            The value of the signal at the switch.

        value:
            The value of the therapy state after the switch.

        state:
            The name of the therapy state.

        direction:
            The direction of the crossing, 1 for a rising and -1 for a falling signal.

        constants:
            The constants the signal reads as `s.<name>`, by name, or `None` for none.

    Raises:
        ValidationError:
            The direction is not -1, 0, or 1, or the signal is not a function.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        signal: Callable[[SimpleNamespace], object],
        threshold: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        value: float = 1.0,
        state: str = 'u',
        direction: int = 1,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.target = target
        self.signal = signal
        self.threshold = threshold
        self.value = value
        self.state = state
        self.direction = direction

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The direction is not -1, 0, or 1, or the signal is not a function.
        """
        super()._check()
        if self.direction not in (-1, 0, 1):
            error_msg = f'The direction of crossing {self.label!r} is {self.direction!r}. Use -1, 0, or 1.'
            raise ValidationError(error_msg)
        if not callable(self.signal):
            error_msg = f'The signal of {self.label!r} is {self.signal!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the switch, an event when the signal crosses the threshold in the direction.

        Args:
            context:
                The namespace of the tumour.
        """
        super()._prepare(context)
        guard = SR(self.signal(context) - context.get_value('threshold'))
        reset = {context.get_value(f'{self.target}.{self.state}'): SR(self.value)}

        self.laws_: list[DynamicLaw] = [
            DynamicLaw(
                events={self.label: {'when': guard, 'reset': reset, 'direction': self.direction, 'stop': False}},
            ),
        ]


def get_therapy_switches(
    signal: Callable[[SimpleNamespace], object],
    h0: float,
    h1: float,
    weights: Mapping[str, float],
) -> list[BaseInteraction]:
    """Return the relay with hysteresis of a signal that starts and stops the therapy.

    The relay starts the therapy above `h1` and stops it below `h0`, and both switches hold the PSA weights the
    signal reads.
    """
    return [
        TherapySwitchInteraction(
            label,
            target='tumour',
            signal=signal,
            threshold=threshold,
            value=value,
            direction=direction,
            constants=dict(weights),
        )
        for label, threshold, value, direction in (('on', h1, 1.0, 1), ('off', h0, 0.0, -1))
    ]
