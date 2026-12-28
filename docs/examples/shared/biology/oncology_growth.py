"""The tumour growth laws and the cell kill of chemotherapy that several oncology scripts share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.populations import GrowthInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import pulse_train
from skcomplex.systems import Interaction
from skcomplex.types import Role


class LogKillInteraction(Interaction):
    """Cell kill proportional to the tumour and to a drug exposure.

    The exposure is given in a train of rectangular doses.

    The kill is `dx/dt = -a x U(t)`, where the exposure `U` is `dose` for `width` time units every `period`, from
    `start` on. Without growth, every dose lowers `log x` by `a dose width`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the tumour.

        a:
            The kill rate per unit of exposure.

        dose:
            The exposure during a dose.

        period:
            The time between the starts of doses.

        width:
            The duration of a dose.

        start:
            The time of the first dose.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 0.5,
        dose: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        period: float = 7.0,
        width: float = 1.0,
        start: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.dose = dose
        self.period = period
        self.width = width
        self.start = start

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the `x` of the target.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.x'), rate=self._get_rate(context))]

    def _get_rate(self, s: SimpleNamespace) -> Expression:
        """Return the rate `-a x U(t)`.

        Args:
            s:
                The namespace of the symbols the laws can use.

        Returns:
            rate:
                The rate of the size of the tumour.
        """
        exposure = pulse_train(s.get_value('time'), self.period, self.width, start=self.start)
        return -s.get_value('a') * s.get_value('dose') * exposure * s.get_value(f'{self.target}.x')


class GompertzGrowthInteraction(GrowthInteraction):
    """Gompertz growth towards a capacity, without harvest.

    The growth is `dx/dt = r x log(K / x(t - tau))`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element or group whose population grows.

        r:
            The growth rate.

        K:
            The capacity.

        tau:
            The delay of the limiting factor, 0 for none.

        state:
            The name of the state of the target that holds the population.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.open(0, oo)] = 0.0719,
        K: Annotated[float, RealSet.open(0, oo)] = 1964.0,
        tau: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        state: str = 'x',
    ) -> None:
        super().__init__(label, target=target, r=r, K=K, tau=tau, form='gompertz', state=state)

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the Gompertz growth, with no harvest.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the namespace of the target.

        Returns:
            rate:
                The rate of the population.
        """
        return self._get_growth(namespace)


class PowerLawGrowthInteraction(GrowthInteraction):
    """Growth that scales as a power of the size, `dx/dt = r x ** p`, without harvest.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element or group whose population grows.

        r:
            The growth rate.

        p:
            The exponent, `2/3` for a growing rim and 1 for exponential growth.

        state:
            The name of the state of the target that holds the population.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: Annotated[float, RealSet.open(0, oo)] = 1.32,
        p: Annotated[float, RealSet.open(0, oo)] = 0.58,
        state: str = 'x',
    ) -> None:
        super().__init__(label, target=target, r=r, p=p, form='power', state=state)

    def _get_rate(self, namespace: SimpleNamespace) -> Expression:
        """Return the power-law growth, with no harvest.

        Args:
            namespace:
                The namespace of the symbols the rate can use, with the namespace of the target.

        Returns:
            rate:
                The rate of the population.
        """
        return self._get_growth(namespace)
