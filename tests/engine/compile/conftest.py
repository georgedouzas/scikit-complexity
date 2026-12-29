"""Share the helpers of the compilation tests."""

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import I

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.spaces import BaseSpace
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Role


class PhaseElement(Element):
    """Complex amplitude `z` with the real frequency `omega`."""

    def __init__(
        self,
        label: str,
        *,
        z: complex = 1.0,
        omega: float = 2.0,
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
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
        constants: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, constants=constants, space=space)
        self.n_members = n_members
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
        pair = context.get_value(self.target)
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
    sigma = values.pop('sigma')
    pair = Element('pair', states=values, constants={'sigma': sigma, 'n_members': size})
    return System(components=[pair, PairNoiseInteraction('noise', conventions=conventions)])


def phase_system(z: complex = 1.0 + 0j, omega: float = 2.0, **settings: object) -> System:
    """Return a complex amplitude `osc.z` that turns as `dz/dt = i omega z`."""
    turn = Interaction(
        'turn',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('osc.z'), rate=I * s.get_value('osc.omega') * s.get_value('osc.z')),
        ],
    )
    return System(components=[PhaseElement('osc', z=z, omega=omega), turn], **settings)


def quadratic_system(element: Element, **settings: object) -> System:
    """Return the complex quadratic map `z -> z^2 + c` of an element with the values `z` and `c`."""
    square = Interaction(
        'square',
        roles={'target': element.label},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value(f'{element.label}.z'),
                update=s.get_value(f'{element.label}.z') ** 2 + s.get_value(f'{element.label}.c'),
            ),
        ],
    )
    return System(components=[element, square], **settings)
