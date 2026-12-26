"""Share the helpers of the compilation tests."""

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import I

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import System
from skcomplex.types import Role


class PhaseElement(Element):
    """Complex amplitude `z` with the real frequency `omega`."""

    def __init__(
        self,
        label: str,
        *,
        z: complex = 1.0,
        omega: float = 2.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.z = z
        self.omega = omega


class QuadraticElement(Element):
    """Complex point `z` with the complex constant `c` of the quadratic map."""

    def __init__(
        self,
        label: str,
        *,
        z: complex = 0.0,
        c: complex = 0.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.z = z
        self.c = c


class PairNoiseInteraction(Interaction):
    """Noise of the two values `x` and `y` of an element, each scaled by the other, on one local process."""

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'pair',
        process: str = 'common',
        conventions: tuple[str, str] = ('ito', 'ito'),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.process = process
        self.conventions = conventions

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of both values on the shared process."""
        super()._prepare(context)
        first, second = self.conventions
        pair = context.target
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=pair.x,
                noise=pair.sigma * pair.y,
                noise_params={'convention': first, 'process': self.process},
            ),
            DynamicLaw(
                target=pair.y,
                noise=pair.sigma * pair.x,
                noise_params={'convention': second, 'process': self.process},
            ),
        ]


def pair_system(size: int | None = None, conventions: tuple[str, str] = ('ito', 'ito')) -> System:
    """Return a pair, or a group of pairs, whose values `x` and `y` take noise on one local process."""
    values: dict[str, object] = {'x': 1.0, 'y': 1.0, 'sigma': 0.5}
    if size is not None:
        values = {name: np.full(size, value) for name, value in values.items()}
    pair = Element('pair', values=values, n_members=size)
    return System(elements=[pair], interactions=[PairNoiseInteraction('noise', conventions=conventions)])


def phase_system(z: complex = 1.0 + 0j, omega: float = 2.0, **settings: object) -> System:
    """Return a complex amplitude `osc.z` that turns as `dz/dt = i omega z`."""
    turn = Interaction(
        'turn',
        roles={'target': 'osc'},
        laws=lambda s: [DynamicLaw(target=s.target.z, rate=I * s.target.omega * s.target.z)],
    )
    return System(elements=[PhaseElement('osc', z=z, omega=omega)], interactions=[turn], **settings)


def quadratic_system(element: Element, **settings: object) -> System:
    """Return the complex quadratic map `z -> z^2 + c` of an element with the values `z` and `c`."""
    square = Interaction(
        'square',
        roles={'target': element.label},
        laws=lambda s: [DynamicLaw(target=s.target.z, update=s.target.z**2 + s.target.c)],
    )
    return System(elements=[element], interactions=[square], **settings)
