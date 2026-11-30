"""Turn the jumps that change a network into jumps that change no value."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ....components.laws import BaseLaw, JumpLaw
from ....components.laws._topology_request import _TopologyRequest
from ...problems._kernel_scope import KernelScope
from ...problems._topology_kernel import TopologyKernel
from .._base import BasePass
from .._compilation import Compilation, Laws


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
        >>> compilation = PassCompiler().prepare(BarabasiAlbertSystem()).run().compilation_
        >>> compilation.request_jumps
        {}
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('reduced',)

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('reduced', 'request_jumps')

    def _run(self, inputs: object = None) -> None:
        """Note the requests of the jumps."""
        compilation = self.compilation_
        compilation.reduced, compilation.request_jumps = self._set_request_jumps_apart(
            Compilation._get_required(compilation.reduced, 'reduced'),
        )

    @staticmethod
    def _set_request_jumps_apart(
        specs: Laws,
    ) -> tuple[Laws, dict[int, tuple[KernelScope, _TopologyRequest]]]:
        """Return laws whose topology request jumps change no state, with the requests.

        Each such jump requests topology changes, and its request is returned.
        """
        requests: dict[int, tuple[KernelScope, _TopologyRequest]] = {}
        result: Laws = []
        for spec, laws in specs:
            kept: list[BaseLaw] = []
            for law in laws:
                request = TopologyKernel._request_of(law) if isinstance(law, JumpLaw) else None
                if not isinstance(law, JumpLaw) or request is None:
                    kept.append(law)
                    continue
                jump = JumpLaw(law.rate, {})
                requests[id(jump)] = (spec, request)
                kept.append(jump)
            result.append((spec, kept))
        return result, requests
