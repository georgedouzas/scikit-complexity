"""Oscillator realizations shared by the physics scripts.

The package holds phase and Stuart-Landau oscillators and their order.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, I, exp, oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import Element, Interaction
from skcomplex.types import Observable, Period, PerMember, Role


def _phase_vector(member: SimpleNamespace) -> Expression:
    """Return the unit vector `exp(i theta)` of a member's phase in the complex plane."""
    return exp(I * member.theta)


def _modulus(name: str, s: SimpleNamespace) -> Expression:
    """Return the modulus of an observable of a system."""
    return abs(getattr(s, name))


def order_parameter(label: str, group: str) -> list[Observable]:
    """Return the complex mean field of a group's phases and its modulus.

    The modulus is the order parameter.

    The mean field `Z = <exp(i theta)>` averages the unit vectors of the phases `theta` of the group's members, and the
    order parameter `r = |Z|` is 0 for scattered phases and 1 for locked phases.

    Args:
        label:
            The label of the order parameter. The mean field has the label `<label>_field`.

        group:
            The path of the group of oscillators, whose members have the phase `theta`.

    Returns:
        observables:
            The mean field and the order parameter.
    """
    return [
        Observable(f'{label}_field', _phase_vector, group=group),
        Observable(label, partial(_modulus, f'{label}_field')),
    ]


class PhaseOscillatorElement(Element):
    """Phase oscillator, a phase `theta` on the circle.

    The phase wraps around the circle, and `PhaseRotationInteraction` turns it at the natural frequency it holds,
    as for a clock, a firefly, or a generator of a power grid. Couplings to other oscillators add to the rate of
    the phase.

    Args:
        label:
            The label of the oscillator or the group.

        theta:
            The initial phase, or one phase per member.

        n_members:
            The number of oscillators, or `None` for one or one per site of the space.

        space:
            The space of the oscillators, or `None` for none.

        on:
            `'edges'` or `'hyperedges'` for one oscillator on every link of a network, or `None` for its sites.

        values:
            Further values by name, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
        on: str | None = None,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space, on=on)
        self.theta = theta


class PhaseRotationInteraction(Interaction):
    """Rotation of the phase `theta` of an oscillator at its natural frequency `omega`, `theta' = omega`.

    The target holds the phase, and the interaction holds the natural frequency of every member, so other interactions
    that read it, such as a frequency-weighted coupling, read `s.<label>.omega`. Couplings to other oscillators add to
    the rate of the phase, as for a clock, a firefly, or a generator of a power grid.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator or the group of oscillators.

        omega:
            The natural frequency of every member, or one number for all.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        omega: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the phase of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.theta').diff(context.get_value('time')),
                rate=context.get_value('omega'),
            ),
        ]


class SitedOscillatorElement(PhaseOscillatorElement):
    """Phase oscillator with a place `x` in a continuous space.

    The place is named after the axis of the space, so it is the position of the oscillator, which couplings within a
    distance read. The phase turns at the natural frequency of a rotation, and the place changes only by the rates
    of interactions.

    Args:
        label:
            The label of the oscillator or the group.

        theta:
            The initial phase.

        x:
            The initial place, one row per member or shared.

        n_members:
            The number of oscillators, or `None` for one.

        space:
            The continuous space of the oscillators, or `None` for none.

        values:
            Further values by name, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, theta=theta, n_members=n_members, space=space, values=values)
        self.x = x


class StuartLandauInteraction(Interaction):
    """Stuart-Landau flow of `z = x + i y`, `z' = tau ((mu + i omega) z - kappa (1 + i beta) |z|^2 z)`.

    The flow is the normal form of a supercritical Hopf bifurcation. For `mu > 0` the oscillator settles on the limit
    cycle of radius `sqrt(mu / kappa)`, which it turns at the frequency `tau (omega - beta mu)`, and for `mu < 0` it
    decays to the fixed point 0. The target holds the values `x` and `y` of `z`, and the interaction holds the natural
    frequency `omega` and the time scale `tau`, one of each per member of a group, as for a laser near threshold, a
    chemical oscillator, or a neuron that starts to fire.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator or the group of oscillators.

        mu:
            The distance from the Hopf bifurcation.

        beta:
            The shear, how the frequency changes with the amplitude.

        kappa:
            The strength of the saturation.

        omega:
            The natural frequency of every member, or one number for all.

        tau:
            The time scale of every member, or one number for all.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        mu: float = 1.0,
        beta: float = 0.0,
        kappa: Annotated[float, RealSet.open(0, oo)] = 1.0,
        omega: Annotated[npt.ArrayLike, PerMember('target')] = 1.0,
        tau: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu
        self.beta = beta
        self.kappa = kappa
        self.omega = omega
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the real and imaginary parts of `z`.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t, mu, beta = (
            context.get_value(self.target),
            context.get_value('time'),
            context.get_value('mu'),
            context.get_value('beta'),
        )
        omega, tau = context.get_value('omega'), context.get_value('tau')
        saturation = context.get_value('kappa') * (s.x**2 + s.y**2)
        self.laws_ = [
            DynamicLaw(target=s.x.diff(t), rate=tau * (mu * s.x - omega * s.y - saturation * (s.x - beta * s.y))),
            DynamicLaw(target=s.y.diff(t), rate=tau * (mu * s.y + omega * s.x - saturation * (s.y + beta * s.x))),
        ]


__all__: list[str] = [
    'PhaseOscillatorElement',
    'PhaseRotationInteraction',
    'SitedOscillatorElement',
    'StuartLandauInteraction',
    'order_parameter',
]
