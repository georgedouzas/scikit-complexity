"""Define the lowered kernels."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections import defaultdict
from dataclasses import KW_ONLY, dataclass

from ..._tags import LawTags, Tags
from ...components.laws import BaseLaw
from ...components.types import Target
from ...enums import FormKind
from ._draw_kernel import DrawKernel
from ._kernel_scope import KernelScope
from ._law_kernel import LawKernel
from ._neighborhood_kernel import _ReductionSchedule
from ._random_stream import RandomStream
from ._reference import Reference


@dataclass(frozen=True)
class _BoundaryLaw(BaseLaw):
    """A law that sets the value a state takes after every solver step.

    After each step of the solver the state takes `value`, an expression of the states, such as a reflection at a wall
    or a wrap around a periodic box. A boundary leaves the equations of a system as they are, so it combines with every
    other law in continuous or discrete time.

    Unlike `EventLaw`, which finds the exact time a guard crosses zero, it corrects the state once per step. Choose
    it when a state must stay inside a domain and the exact time of contact does not matter.

    It appears in many fields. Particles in a periodic box wrap around its edges, a random walker reflects off a wall,
    and an angle wraps into the interval from minus pi to pi.

    Args:
        target:
            The symbol of a scalar state, or the column of symbols of a vector state.

        value:
            A symbolic expression, a `Call`, or a callable `f(t, values)` that gives the new value.

        label:
            The name of the law, or the empty string for a law without one.
    """

    target: Target
    value: object
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'UpdateLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the state the boundary sets."""
        return (self.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law, its kind, form, times, and spaces."""
        return Tags('law', law_tags=LawTags('update', 'boundary'))

    def _check(self) -> None:
        """Raise an error for a value that is a NumPy array."""
        super()._check()
        self._check_array('value')

    def _get_value(self, inputs: object) -> object:
        """Return the new value at given values of the symbols it reads.

        Args:
            inputs:
                A mapping from the name of every symbol the law reads to its value.

        Returns:
            value:
                The new value.
        """
        return self._evaluate(self.value, inputs)


@dataclass(frozen=True)
class LoweredKernels:
    """A set of the kernels the laws of a system compile to, by kind of law.

    After it lowers every law, the compiler holds the kernels of every kind of law in the order they run, the changes of
    every jump, the law every value came from, and the reductions, draws, and random stream the kernels read, such as
    the rate kernel of the growth of a population. Later passes build the problem from it. It holds the compiled laws of
    an epidemic, a reactor, and a market.

    Read more in the user guide, under Extend the library.

    Args:
        kernels:
            The kernels of every law kind, in evaluation order.

        jump_changes:
            The state changes of every jump output, keyed by the output's identity.

        laws:
            The kernel scope and the law every output was lowered from, keyed by the output's identity.

        form:
            The form of the problem, which a backend writes the numeric functions of, or `None` before it is known.

        size:
            The size of the state vector.

        reductions:
            The reductions the kernels read, evaluated before them at every evaluation, or `None`.

        draws:
            The random values a stochastic map draws at every step into the parameter vector extended after its
            parameters, or `None` for a deterministic problem.

        stream:
            The random stream the functions of the laws receive, or `None`.

    See Also:
        LawKernel: One kernel of laws.

    Examples:
        >>> from collections import defaultdict
        >>> from skcomplex.core.engine.problems._lowered_kernels import LoweredKernels
        >>> LoweredKernels(defaultdict(list), {}, {}, size=3).size
        3
    """

    kernels: defaultdict[type, list[LawKernel]]
    jump_changes: dict[int, list[tuple[Reference, object]]]
    laws: dict[int, tuple[KernelScope, BaseLaw]]
    form: FormKind | None = None
    size: int = 0
    reductions: _ReductionSchedule | None = None
    draws: DrawKernel | None = None
    stream: RandomStream | None = None
