"""Electrical realizations shared by the engineering packages.

They are circuit components that join the nodes of a circuit.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated, ClassVar

from sage.all__sagemath_symbolics import SR, Expression, exp, oo
from sage.sets.real_set import RealSet

from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, ConstraintLaw, StaticLaw
from skcomplex.types import Role

__all__: list[str] = [
    'BranchInteraction',
    'CapacitorInteraction',
    'ChuaDiodeInteraction',
    'CurrentSourceInteraction',
    'DiodeInteraction',
    'GroundInteraction',
    'InductorInteraction',
    'OperationalAmplifierInteraction',
    'ResistorInteraction',
    'VoltageSourceInteraction',
]


POSITIVE = RealSet.open(0, oo)


class BranchInteraction(Interaction):
    """Component between the nodes `a` and `b` whose current flows from `a` to `b`.

    Every node holds its potential `v`, and the currents of the components that join a node add into its balance,
    which is zero, as Kirchhoff's current law says. A subclass returns its current from `_get_current`, or its own laws
    from `_get_branch_laws` when the current is a value of its own. A resistor, a diode, and a source in a circuit are
    such components, as a pipe between two tanks or a road between two towns would be.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the current leaves.

        b:
            The path of the node the current enters.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (ConstraintLaw,)

    def __init__(self, label: str, *, a: Role, b: Role) -> None:
        super().__init__(label)
        self.a = a
        self.b = b

    def _get_current(self, s: SimpleNamespace) -> Expression:
        """Return the current from `a` to `b`, zero for a component that sets its laws in `_get_branch_laws`."""
        del s
        return SR.zero()

    def _get_branch_laws(self, s: SimpleNamespace) -> list[BaseTerm]:
        """Return the laws of the component, the current into the balances of both nodes by default."""
        current = self._get_current(s)
        return [StaticLaw(constraint=-current == 0, over=s.a.v), StaticLaw(constraint=current == 0, over=s.b.v)]

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the laws of the component.

        Args:
            context:
                The namespace of the nodes it joins.
        """
        super()._prepare(context)
        self.laws_: list[BaseTerm] = self._get_branch_laws(context)


class ResistorInteraction(BranchInteraction):
    """Resistor that obeys Ohm's law, with the current `(a.v - b.v) / R`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the current leaves.

        b:
            The path of the node the current enters.

        R:
            The resistance.
    """

    def __init__(self, label: str, *, a: Role, b: Role, R: Annotated[float, POSITIVE] = 1.0) -> None:
        super().__init__(label, a=a, b=b)
        self.R = R

    def _get_current(self, s: SimpleNamespace) -> Expression:
        """Return the current of Ohm's law."""
        current: Expression = (s.a.v - s.b.v) / s.R
        return current


class CapacitorInteraction(BranchInteraction):
    """Capacitor whose voltage `u` and current `i` live on the element `branch`.

    It has `C u' = i` and `u = a.v - b.v`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the current leaves.

        b:
            The path of the node the current enters.

        branch:
            The path of the element that holds the voltage `u` and the current `i` of the capacitor.

        C:
            The capacitance.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Role,
        b: Role,
        branch: Role,
        C: Annotated[float, POSITIVE] = 1.0,
    ) -> None:
        super().__init__(label, a=a, b=b)
        self.branch = branch
        self.C = C

    def _get_branch_laws(self, s: SimpleNamespace) -> list[BaseTerm]:
        """Return the charge balance, the voltage, and the current into the balances of both nodes."""
        u, i = s.branch.u, s.branch.i
        return [
            StaticLaw(constraint=s.C * u.diff(s.t) == i, over=u),
            StaticLaw(constraint=u == s.a.v - s.b.v, over=i),
            StaticLaw(constraint=-i == 0, over=s.a.v),
            StaticLaw(constraint=i == 0, over=s.b.v),
        ]


class InductorInteraction(BranchInteraction):
    """Inductor whose current `i` lives on the element `branch`, with `L i' = a.v - b.v`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the current leaves.

        b:
            The path of the node the current enters.

        branch:
            The path of the element that holds the current `i` of the inductor.

        L:
            The inductance.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Role,
        b: Role,
        branch: Role,
        L: Annotated[float, POSITIVE] = 1.0,
    ) -> None:
        super().__init__(label, a=a, b=b)
        self.branch = branch
        self.L = L

    def _get_branch_laws(self, s: SimpleNamespace) -> list[BaseTerm]:
        """Return the voltage of the inductor and its current into the balances of both nodes."""
        i = s.branch.i
        return [
            StaticLaw(constraint=s.L * i.diff(s.t) == s.a.v - s.b.v, over=i),
            StaticLaw(constraint=-i == 0, over=s.a.v),
            StaticLaw(constraint=i == 0, over=s.b.v),
        ]


class VoltageSourceInteraction(BranchInteraction):
    """Ideal source that holds the node `a` at the voltage `V` above the node `b`.

    Its current `i`, from `a` through the source to `b`, lives on the element `branch`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the positive node.

        b:
            The path of the negative node.

        branch:
            The path of the element that holds the current `i` of the source.

        V:
            The voltage.
    """

    def __init__(self, label: str, *, a: Role, b: Role, branch: Role, V: float = 1.0) -> None:
        super().__init__(label, a=a, b=b)
        self.branch = branch
        self.V = V

    def _get_branch_laws(self, s: SimpleNamespace) -> list[BaseTerm]:
        """Return the voltage of the source as the equation of its current, and the current into both balances."""
        i = s.branch.i
        return [
            StaticLaw(constraint=s.a.v - s.b.v == s.V, over=i),
            StaticLaw(constraint=-i == 0, over=s.a.v),
            StaticLaw(constraint=i == 0, over=s.b.v),
        ]


class CurrentSourceInteraction(BranchInteraction):
    """Ideal source that drives the constant current `current` from `b` through the source to `a`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the source drives the current into.

        b:
            The path of the node the source draws the current from.

        current:
            The current the source drives into `a`.
    """

    def __init__(self, label: str, *, a: Role, b: Role, current: float = 1.0) -> None:
        super().__init__(label, a=a, b=b)
        self.current = current

    def _get_current(self, s: SimpleNamespace) -> Expression:
        """Return the current from `a` to `b`, the opposite of the current the source drives."""
        current: Expression = -s.current
        return current


class GroundInteraction(Interaction):
    """Reference that holds the potential of a node at zero.

    The current that the ground feeds into the node, `i` of the element `branch`, balances the node.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        node:
            The path of the node held at zero potential.

        branch:
            The path of the element that holds the current `i` from the ground into the node.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (ConstraintLaw,)

    def __init__(self, label: str, *, node: Role, branch: Role) -> None:
        super().__init__(label)
        self.node = node
        self.branch = branch

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the zero potential as the equation of the current, and the current into the balance of the node.

        Args:
            context:
                The namespace of the node and the branch.
        """
        super()._prepare(context)
        i = context.branch.i
        self.laws_: list[BaseTerm] = [
            StaticLaw(constraint=context.node.v == 0, over=i),
            StaticLaw(constraint=i == 0, over=context.node.v),
        ]


class DiodeInteraction(BranchInteraction):
    """Exponential diode, with the current `Is (exp((a.v - b.v) / Vt) - 1)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the anode.

        b:
            The path of the cathode.

        Is:
            The saturation current.

        Vt:
            The thermal voltage.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Role,
        b: Role,
        Is: Annotated[float, POSITIVE] = 1e-6,
        Vt: Annotated[float, POSITIVE] = 0.025,
    ) -> None:
        super().__init__(label, a=a, b=b)
        self.Is = Is
        self.Vt = Vt

    def _get_current(self, s: SimpleNamespace) -> Expression:
        """Return the current of the diode."""
        current: Expression = s.Is * (exp((s.a.v - s.b.v) / s.Vt) - 1)
        return current


class ChuaDiodeInteraction(BranchInteraction):
    """Nonlinear resistor of Chua's circuit.

    At the voltage `u = a.v - b.v` it has the current `m1 u + (m0 - m1) (|u + 1| - |u - 1|) / 2`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the current leaves.

        b:
            The path of the node the current enters.

        m0:
            The slope of the characteristic inside the breakpoints.

        m1:
            The slope of the characteristic outside the breakpoints.
    """

    def __init__(self, label: str, *, a: Role, b: Role, m0: float = -8 / 7, m1: float = -5 / 7) -> None:
        super().__init__(label, a=a, b=b)
        self.m0 = m0
        self.m1 = m1

    def _get_current(self, s: SimpleNamespace) -> Expression:
        """Return the current of the nonlinear resistor."""
        voltage = s.a.v - s.b.v
        current: Expression = s.m1 * voltage + (s.m0 - s.m1) * (abs(voltage + 1) - abs(voltage - 1)) / 2
        return current


class OperationalAmplifierInteraction(Interaction):
    """Ideal operational amplifier.

    Its inputs `p` and `n` draw no current, and its output drives the node `out` with the current `i` of the element
    `branch` that holds both inputs at equal potentials. The output current returns through the supply of the
    amplifier, so no balance takes it back.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        p:
            The path of the noninverting input node.

        n:
            The path of the inverting input node.

        out:
            The path of the output node.

        branch:
            The path of the element that holds the output current `i`.
    """

    _law_classes: ClassVar[tuple[type[BaseTerm], ...]] = (ConstraintLaw,)

    def __init__(self, label: str, *, p: Role, n: Role, out: Role, branch: Role) -> None:
        super().__init__(label)
        self.p = p
        self.n = n
        self.out = out
        self.branch = branch

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the equal potentials of the inputs as the equation of the output current, which feeds the output node.

        Args:
            context:
                The namespace of the nodes it joins.
        """
        super()._prepare(context)
        i = context.branch.i
        self.laws_: list[BaseTerm] = [
            StaticLaw(constraint=context.p.v == context.n.v, over=i),
            StaticLaw(constraint=i == 0, over=context.out.v),
        ]
