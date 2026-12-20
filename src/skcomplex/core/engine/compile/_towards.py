"""Set apart the weights by which network requests choose their nodes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import replace

from sage.all__sagemath_symbolics import SR

from ...components.laws import BaseLaw, UpdateLaw
from ...errors import ValidationError
from .._enums import ReadKind
from ..problems._kernel_scope import KernelScope
from ..problems._topology_kernel import TopologyKernel
from ._base import BasePass
from ._compilation import Compilation, _Block, _Declarations
from ._scopes import ScopesPass
from ._topology_functions import TopologyFunctionsPass, _Weight


class TowardsPass(BasePass):
    """A pass that sets apart the weights by which network requests choose their nodes.

    A request may choose the nodes it links to by a weight, such as the degree of every node, so a newcomer links to
    popular nodes more often. The pass reads every weight as a law of the nodes, for every request.

    Read more in the user guide, under Extend the library.

    See Also:
        MaskRequestsPass: Silences the requests of free rows.

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import UpdateLaw
        >>> from skcomplex.core.components.laws.utils import neighbors
        >>> from skcomplex.core.components.spaces import NetworkSpace
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> from skcomplex.core.systems import System
        >>> space = NetworkSpace(nx.complete_graph(3))
        >>> growth = Interaction('growth', laws=[UpdateLaw(None, 1, request='add-node',
        ...     request_params={'edges': 2, 'toward': lambda node: neighbors(1)})])
        >>> nodes = Element('nodes', values={'x': 0.0}, space=space)
        >>> system = System(elements=[nodes], interactions=[growth], space=space)
        >>> compilation = PassCompiler().prepare(system).apply().compilation_
        >>> [scope.owner for scope, _ in compilation.drawn_apart]
        ['growth', 'nodes']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('drawn_apart', 'drawn', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('drawn_apart',)

    def _apply(self, inputs: object = None) -> None:
        """Set the weights of the requests apart."""
        compilation = self.compilation_
        apart = Compilation._get_required(compilation.drawn_apart, 'drawn_apart')
        towards = self._get_toward_scopes(
            [*Compilation._get_required(compilation.drawn, 'drawn'), *apart],
            Compilation._get_required(compilation.layout, 'layout'),
        )
        compilation.drawn_apart = [*apart, *towards]

    @staticmethod
    def _get_node_block(space: object, declarations: _Declarations) -> _Block:
        """Return the first variable group on the nodes of a network."""
        for block in declarations.capacity.values():
            if block.node.get_placement() == 'sites' and block.node.space is space:
                return block
        error_msg = 'A topology request changes a network without a variable group on its nodes. Add one.'
        raise ValidationError(error_msg)

    @staticmethod
    def _get_toward_scopes(
        scopes: list[tuple[KernelScope, list[BaseLaw]]],
        declarations: _Declarations,
    ) -> list[tuple[KernelScope, list[BaseLaw]]]:
        """Return the scopes of the nodes of every request with a weight or a score."""
        towards: list[tuple[KernelScope, list[BaseLaw]]] = []
        for scope, laws in scopes:
            for law in laws:
                request = TopologyKernel._request_of(law)
                if request is None or (request.toward is None and request.score is None):
                    continue
                space, _ = TopologyFunctionsPass._request_network(scope, declarations)
                nodes = TowardsPass._get_node_block(space, declarations)
                node_scope = ScopesPass._get_member_scope(nodes, declarations.time)
                shared = {item: read for item, read in scope.references.items() if read.source is ReadKind.SINGLE}
                references = {**shared, **node_scope.references}
                namespace = ScopesPass._copy_with_source(nodes, node_scope.namespace, references)
                weights: list[BaseLaw] = [
                    UpdateLaw(_Weight(request, score=part == 'score', network=id(space)), SR(function(namespace)))
                    for part, function in (('toward', request.toward), ('score', request.score))
                    if function is not None
                ]
                towards.append((replace(node_scope, references=references), weights))
        return towards
