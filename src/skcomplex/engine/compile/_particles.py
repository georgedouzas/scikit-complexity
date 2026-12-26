"""Add the laws by which the boundary of a continuous space acts on positions."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from sage.all__sagemath_symbolics import SR

from ...components.laws.terms import BaseTerm
from ...components.laws.utils import either, mod, where
from ...components.spaces import ContinuousSpace
from ...enums import VariableKind
from .._utils import components_of, declarations_of
from ..problems._kernel_scope import KernelScope
from ..problems._lowered_kernels import _BoundaryLaw
from ._base import BasePass
from ._compilation import Compilation, _Block


class BoundaryLawsPass(BasePass):
    """A pass that adds the laws by which the edge of a space acts on positions.

    A periodic box wraps a particle that leaves it back in at the other side, and a wall reflects it. The pass adds
    these laws to every element or group with positions in a continuous space.

    Read more in the user guide, under Extend the library.

    See Also:
        ContinuousSpace: A space of real positions with its boundary.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.components.spaces import ContinuousSpace
        >>> from skcomplex.systems import System
        >>> from skcomplex.engine.compile._pass_compiler import PassCompiler
        >>> box = ContinuousSpace(extent=(10.0,), boundary='periodic')
        >>> drift = Interaction('drift', roles={'target': 'gas'}, laws=lambda s: [DynamicLaw(target=s.target.x,
        ...     rate=1.0)])
        >>> gas = Element('gas', values={'x': [1.0, 2.0]}, n_members=2, space=box)
        >>> system = System(elements=[gas], interactions=[drift], space=box)
        >>> compilation = PassCompiler().prepare(system).compilation_
        >>> [str(law.value) for _, laws, _ in compilation.collected for law in laws][0]
        'mod(x_gas, 10.0)'
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('collected',)

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('collected',)

    def _apply(self, inputs: object = None) -> None:
        """Add the boundary laws of continuous spaces."""
        compilation = self.compilation_
        compilation.collected = [
            (scope, [*laws, *self._get_space_boundary_laws(block, scope)], block)
            for scope, laws, block in Compilation._get_required(compilation.collected, 'collected')
        ]

    @staticmethod
    def _get_space_boundary_laws(block: _Block, scope: KernelScope) -> list[BaseTerm]:
        """Return the laws by which a continuous space boundary acts on a component."""
        space = block.node.space
        if (
            block.node.interaction
            or block.node.is_agent
            or not isinstance(space, ContinuousSpace)
            or space.boundary == 'open'
        ):
            return []
        declarations = declarations_of(block.node.component_type, VariableKind.STATE)
        laws: list[BaseTerm] = []
        for name, declaration in declarations.items():
            if declaration.is_place:
                sides = space.extent_
            elif declaration.role == 'position' and name in space.axes_:
                sides = (space.extent_[space.axes_.index(name)],)
            else:
                continue
            velocity_name = f'{name}_d1' if declaration.order > 1 else None
            positions = [SR(item) for item in components_of(getattr(scope.namespace, name))]
            velocities = (
                [SR(item) for item in components_of(getattr(scope.namespace, velocity_name))]
                if velocity_name
                else [None] * len(positions)
            )
            for position, velocity, side in zip(positions, velocities, sides, strict=True):
                if space.boundary == 'periodic':
                    laws.append(_BoundaryLaw(position, mod(position, side)))
                    continue
                below, above = position < 0, position > side
                laws.append(
                    _BoundaryLaw(position, where(below, -position, where(above, 2 * side - position, position))),
                )
                if velocity is not None:
                    laws.append(_BoundaryLaw(velocity, where(either(below, above), -velocity, velocity)))
        return laws
