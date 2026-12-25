"""Circuit realizations that several engineering gallery scripts share.

They are the Kirchhoff voltage law of a series circuit and the circuit of Chua.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated, ClassVar

from sage.all__sagemath_symbolics import cos, oo
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, ConstraintLaw, StaticLaw
from skcomplex.types import Role


class KirchhoffVoltageInteraction(Interaction):
    """Kirchhoff's voltage law of a series RLC loop driven by a sinusoidal source.

    The charge `q` of the loop follows `L q'' + R q' + q / C = V cos(omega t)`, with the inductance `L`, the resistance
    `R`, and the capacitance `C` of the loop. The same equation rings down a loop without a source, `V = 0`, and holds
    for a mass on a damped spring, with the mass, the damping, and the compliance in place of `L`, `R`, and `C`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the loop, which holds the charge.

        state:
            The name of the charge of the loop.

        L:
            The inductance of the loop.

        R:
            The resistance of the loop.

        C:
            The capacitance of the loop.

        V:
            The amplitude of the source voltage.

        omega:
            The angular frequency of the source.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (ConstraintLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'q',
        L: Annotated[float, RealSet.open(0, oo)] = 1.0,
        R: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        C: Annotated[float, RealSet.open(0, oo)] = 1.0,
        V: float = 0.0,
        omega: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.L = L
        self.R = R
        self.C = C
        self.V = V
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the voltage law of the loop.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        loop, t = context.target, context.t
        q = getattr(loop, self.state)
        law = StaticLaw(
            constraint=context.L * q.diff(t, 2) + context.R * q.diff(t) + q / context.C
            == context.V * cos(context.omega * t),
        )
        self.laws_: list[BaseTerm] = [law]


class ChuaCircuitElement(Element):
    """Chua circuit, with the voltages `x` and `y` of its capacitors and the current `z` of its inductor.

    The interactions of `ChuaSystem` and `MixedModeChuaSystem` change the three states.

    Args:
        label:
            The label of the circuit.

        x:
            The initial voltage of the first capacitor.

        y:
            The initial voltage of the second capacitor.

        z:
            The initial current of the inductor.
    """

    def __init__(self, label: str, *, x: float = 0.1, y: float = 0.0, z: float = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.z = z
