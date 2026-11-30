"""Make the network requests of free rows of a growing group ask for nothing."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ....components.laws import BaseLaw, UpdateLaw
from ..._utils import vector
from ...enums import ReadKind
from ...problems._edge_search import EdgeSearch
from ...problems._kernel_scope import KernelScope
from .._base import BasePass
from .._compilation import ACTIVE, Compilation, _Declarations


class MaskRequestsPass(BasePass):
    """A pass that silences the network requests of the free rows of a group.

    A group that grows keeps free rows for members not born yet, and the pass makes the requests of these rows vanish,
    so only members present add nodes or edges.

    Read more in the user guide, under Extend the library.

    See Also:
        SplitRequestsPass: Sets the requests apart.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> compilation = PassCompiler().prepare(BarabasiAlbertSystem()).run().compilation_
        >>> [spec.owner for spec, _ in compilation.drawn_apart]
        ['growth', 'nodes']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('drawn_apart', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('drawn_apart',)

    def _run(self, inputs: object = None) -> None:
        """Mask the requests of the update laws set apart."""
        compilation = self.compilation_
        declarations = Compilation._get_required(compilation.layout, 'layout')
        compilation.drawn_apart = [
            (spec, self._get_masked_requests(spec, laws, declarations))
            for spec, laws in Compilation._get_required(compilation.drawn_apart, 'drawn_apart')
        ]

    @staticmethod
    def _get_masked_requests(spec: KernelScope, laws: list[BaseLaw], declarations: _Declarations) -> list[BaseLaw]:
        """Return update laws that request topology changes, masked on free rows.

        Their probabilities vanish on free rows.
        """
        mask = MaskRequestsPass._mask_of(spec, declarations)
        if mask is None:
            return laws
        return [
            (
                UpdateLaw(
                    None,
                    MaskRequestsPass._get_masked_value(law.value, mask),
                    request=law.request,
                    request_params=law.request_params,
                )
                if isinstance(law, UpdateLaw)
                else law
            )
            for law in laws
        ]

    @staticmethod
    def _get_activity_symbol(spec: KernelScope, group: str | None) -> Expression | None:
        """Return the symbol of the activity of the rows of a capacity group.

        The spec reads it per member, and it is `None` otherwise.

        Args:
            spec:
                The kernel spec.

            group:
                The path of the group, or `None`.

        Returns:
            activity:
                The symbol, or `None`.
        """
        name = f'{group}.{ACTIVE}'
        return next(
            (
                item
                for item, reference in spec.references.items()
                if reference.entry.name == name and reference.source is ReadKind.MEMBER
            ),
            None,
        )

    @staticmethod
    def _mask_of(spec: KernelScope, declarations: _Declarations) -> Expression | None:
        """Return the activity of the rows a spec runs on.

        The rows are the edges of a changing layer or the members of a capacity group.

        Args:
            spec:
                The kernel spec.

            declarations:
                The declarations of the components.

        Returns:
            mask:
                The symbol of the activity, or `None` for a spec that runs on no capacity rows.
        """
        if isinstance(spec.pairs, EdgeSearch) and spec.pairs.source is not None:
            name = spec.pairs.source.name.rpartition('.')[0]
            return MaskRequestsPass._get_activity_symbol(spec, name)
        if spec.group in declarations.capacity:
            return MaskRequestsPass._get_activity_symbol(spec, spec.group)
        return None

    @staticmethod
    def _get_masked_value(value: object, mask: Expression) -> object:
        """Return a law value that vanishes on the free rows of a capacity layout.

        Args:
            value:
                The law value.

            mask:
                The activity of the rows.

        Returns:
            value:
                The masked value, or the value itself when it is neither symbolic nor a number.
        """
        if isinstance(value, FreeModuleElement):
            return vector(SR(item) * mask for item in value)
        if isinstance(value, Expression | int | float):
            return SR(value) * mask
        return value
