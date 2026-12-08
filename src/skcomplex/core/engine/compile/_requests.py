"""Set apart, silence, and note the network requests of laws."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from sage.all__sagemath_symbolics import SR, Expression
from sage.modules.free_module_element import FreeModuleElement

from ...components.laws import BaseLaw, JumpLaw, UpdateLaw
from .._enums import ReadKind
from .._utils import vector
from ..problems._kernel_scope import KernelScope
from ..problems._topology_kernel import TopologyKernel, _TopologyRequest
from ._base import BasePass
from ._compilation import ACTIVE, BlockLaws, Compilation, Laws, _Declarations


class SplitRequestsPass(BasePass):
    """A pass that sets apart the update laws that change the shape of a network.

    An update law may ask for a new node or edge, such as a newcomer to a network who links to popular nodes. The pass
    sets such laws apart, since they change the network and not a value.

    Read more in the user guide, under Extend the library.

    See Also:
        TopologyFunctionsPass: Compiles the changes of the network.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> compilation = PassCompiler().prepare(BarabasiAlbertSystem(random_state=0)).compilation_
        >>> [scope.owner for scope, _ in compilation.apart]
        ['growth']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('collected', 'apart')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('collected', 'apart')

    def _apply(self, inputs: object = None) -> None:
        """Set the update laws that request topology changes apart."""
        compilation = self.compilation_
        collected: BlockLaws = []
        apart = Compilation._get_required(compilation.apart, 'apart')
        for scope, laws, block in Compilation._get_required(compilation.collected, 'collected'):
            kept, updates = self._split_requests(laws)
            collected.append((scope, kept, block))
            if updates:
                apart.append((scope, updates))
        compilation.collected = collected

    @staticmethod
    def _split_requests(laws: list[BaseLaw]) -> tuple[list[BaseLaw], list[BaseLaw]]:
        """Return the laws of a scope without its topology request updates, and those.

        They are the update laws that request topology changes.
        """
        updates: list[BaseLaw] = [
            law for law in laws if isinstance(law, UpdateLaw) and TopologyKernel._request_of(law) is not None
        ]
        kept = [law for law in laws if not any(law is item for item in updates)]
        return kept, updates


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
        >>> compilation = PassCompiler().prepare(BarabasiAlbertSystem(random_state=0)).apply().compilation_
        >>> [scope.owner for scope, _ in compilation.drawn_apart]
        ['growth', 'nodes']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('drawn_apart', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('drawn_apart',)

    def _apply(self, inputs: object = None) -> None:
        """Mask the requests of the update laws set apart."""
        compilation = self.compilation_
        declarations = Compilation._get_required(compilation.layout, 'layout')
        compilation.drawn_apart = [
            (scope, self._get_masked_requests(scope, laws, declarations))
            for scope, laws in Compilation._get_required(compilation.drawn_apart, 'drawn_apart')
        ]

    @staticmethod
    def _get_masked_requests(scope: KernelScope, laws: list[BaseLaw], declarations: _Declarations) -> list[BaseLaw]:
        """Return update laws that request topology changes, masked on free rows.

        Their probabilities vanish on free rows.
        """
        mask = MaskRequestsPass._mask_of(scope, declarations)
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
    def _get_activity_symbol(scope: KernelScope, group: str | None) -> Expression | None:
        """Return the symbol of the activity of the rows of a capacity group.

        The scope reads it per member, and it is `None` otherwise.

        Args:
            scope:
                The kernel scope.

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
                for item, reference in scope.references.items()
                if reference.entry.name == name and reference.source is ReadKind.MEMBER
            ),
            None,
        )

    @staticmethod
    def _mask_of(scope: KernelScope, declarations: _Declarations) -> Expression | None:
        """Return the activity of the rows a scope runs on.

        The rows are the edges of a changing layer or the members of a capacity group.

        Args:
            scope:
                The kernel scope.

            declarations:
                The declarations of the components.

        Returns:
            mask:
                The symbol of the activity, or `None` for a scope that runs on no capacity rows.
        """
        if scope.pairs is not None and scope.pairs.method == 'edges' and scope.pairs.source is not None:
            name = scope.pairs.source.name.rpartition('.')[0]
            return MaskRequestsPass._get_activity_symbol(scope, name)
        if scope.group in declarations.capacity:
            return MaskRequestsPass._get_activity_symbol(scope, scope.group)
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


class RequestJumpsPass(BasePass):
    """A pass that turns jumps that change a network into jumps that change no value.

    A jump law may ask for a new node or edge at random times, such as a contact made between two people. The pass keeps
    the jump with no change of value and notes the request, which the run applies when the jump fires.

    Read more in the user guide, under Extend the library.

    See Also:
        TopologyFunctionsPass: Compiles the changes of the network.

    Examples:
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.systems.mathematics.networks import BarabasiAlbertSystem
        >>> compilation = PassCompiler().prepare(BarabasiAlbertSystem(random_state=0)).apply().compilation_
        >>> compilation.request_jumps
        {}
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('reduced',)

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('reduced', 'request_jumps')

    def _apply(self, inputs: object = None) -> None:
        """Note the requests of the jumps."""
        compilation = self.compilation_
        compilation.reduced, compilation.request_jumps = self._set_request_jumps_apart(
            Compilation._get_required(compilation.reduced, 'reduced'),
        )

    @staticmethod
    def _set_request_jumps_apart(
        scopes: Laws,
    ) -> tuple[Laws, dict[int, tuple[KernelScope, _TopologyRequest]]]:
        """Return laws whose topology request jumps change no state, with the requests.

        Each such jump requests topology changes, and its request is returned.
        """
        requests: dict[int, tuple[KernelScope, _TopologyRequest]] = {}
        result: Laws = []
        for scope, laws in scopes:
            kept: list[BaseLaw] = []
            for law in laws:
                request = TopologyKernel._request_of(law) if isinstance(law, JumpLaw) else None
                if not isinstance(law, JumpLaw) or request is None:
                    kept.append(law)
                    continue
                jump = JumpLaw(law.rate, {})
                requests[id(jump)] = (scope, request)
                kept.append(jump)
            result.append((scope, kept))
        return result, requests
