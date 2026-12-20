"""Add the gains and losses of encounter laws to the rates."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import replace

import numpy as np

from ...errors import PipelineError
from ...types import Array, VectorFunction
from ..problems import RunState
from ..problems._encounter_kernel import EncounterKernel
from ._base import BasePass
from ._compilation import Compilation, _ProblemFunctions


class EncounterFunctionsPass(BasePass):
    """A pass that adds the gains and losses of encounter laws to the rates.

    Every encounter moves density from one class to another, and the pass adds the gain of the new class and the loss of
    the old one to the rates that the solver integrates.

    Read more in the user guide, under Extend the library.

    See Also:
        CompileEncountersPass: Compiles the encounters.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.components.laws.utils import bilinear
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.engine.compile._pass_compiler import PassCompiler
        >>> table = np.full((2, 2, 2), 0.5)
        >>> talks = Interaction('talks', roles={'target': 'opinions'},
        ...     laws=lambda s: [RateLaw(s.target.x, bilinear(1.0, table, s.target.x, s.target.x, conserved=True))])
        >>> opinions = Element('opinions', values={'x': [0.5, 0.5]}, space=LatticeSpace(2, boundary='fixed'))
        >>> system = System(elements=[opinions], interactions=[talks])
        >>> compilation = PassCompiler().prepare(system).apply().compilation_
        >>> list(compilation.functions.equations)
        ['opinions.x[i]']
    """

    def _get_reads(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass reads."""
        return ('functions', 'encounters', 'layout')

    def _get_writes(self) -> tuple[str, ...]:
        """Return the fields of the compilation the pass writes."""
        return ('functions',)

    def _apply(self, inputs: object = None) -> None:
        """Add the rates of the encounter laws to the drift."""
        compilation = self.compilation_
        functions, encounters = compilation.functions, compilation.encounters
        if functions is None or encounters is None:
            error_msg = 'EncounterFunctionsPass reads the numeric functions and the encounters, which no pass wrote.'
            raise PipelineError(error_msg)
        size = Compilation._get_required(compilation.layout, 'layout').ends[True]
        compilation.functions = self._copy_with_encounters(functions, encounters, size)

    @staticmethod
    def _copy_with_encounters(
        functions: _ProblemFunctions,
        encounters: tuple[EncounterKernel, ...],
        size: int,
    ) -> _ProblemFunctions:
        """Add the gain and loss rates of encounter laws to the drift."""
        if not encounters:
            return functions

        def encountered_of(base: VectorFunction | None) -> VectorFunction:
            def encountered(t: float, x: Array, p: Array) -> Array:
                rates = np.zeros(size) if base is None else np.array(base(t, x, p), dtype=float)
                for encounter in encounters:
                    rates += np.asarray(encounter.apply(RunState(t, x, p)).values_, dtype=float)
                return rates

            return encountered

        sources = None if functions.sources is None else encountered_of(functions.sources)
        return replace(functions, drift=encountered_of(functions.drift), sources=sources, accelerated=None)
