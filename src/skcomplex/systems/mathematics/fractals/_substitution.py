"""Fractal systems built by substitution.

The module covers the Koch curve, the Cantor set, and the Sierpiński triangle and carpet.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.rewriting import PatchElement, ProductionLaw, RewritingInteraction, SubstitutionLaw, WordElement
from ...general.rewriting.types import Placement, Vertices

SHAPES = ('triangle', 'carpet')
LARGEST_RATIO = 0.5


class CantorInteraction(Interaction):
    """Removal of the middle of every interval of a patch.

    Each interval is replaced by its first and its last part of the length `ratio`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the patch of intervals.

        ratio:
            The length of each kept part relative to its interval.

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import CantorInteraction
        >>> CantorInteraction('removal', target='cantor', ratio=0.25).ratio
        0.25
    """

    _law_classes = (SubstitutionLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        ratio: Annotated[float, RealSet.open(0, oo)] = 1 / 3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.ratio = ratio

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the substitution of every interval by its two outer parts.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        pieces = [
            ('interval', {'scale': context.ratio}),
            ('interval', {'scale': context.ratio, 'translation': (1 - context.ratio, 0)}),
        ]
        self.laws_: list[BaseLaw] = [SubstitutionLaw('interval', pieces)]


class SierpinskiInteraction(Interaction):
    """Replacement of every triangle or square of a patch by the scaled copies of the Sierpiński triangle or carpet.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the patch.

        shape:
            `'triangle'` or `'carpet'`.

    Raises:
        ValidationError:
            The shape is unknown.

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import SierpinskiInteraction
        >>> SierpinskiInteraction('copies', target='sierpinski', shape='carpet').shape
        'carpet'
    """

    _law_classes = (SubstitutionLaw,)

    def __init__(self, label: str, *, target: Role, shape: str = 'triangle') -> None:
        super().__init__(label)
        self.target = target
        self.shape = shape

    def _check(self) -> None:
        """Raise an error for an unknown shape.

        Raises:
            ValidationError:
                The shape is unknown.
        """
        super()._check()
        self._get_sierpinski_tiles(self.shape)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the substitution of every polygon by its scaled copies.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        prototile, _, pieces = self._get_sierpinski_tiles(self.shape)
        self.laws_: list[BaseLaw] = [SubstitutionLaw(prototile, pieces)]

    @staticmethod
    def _get_sierpinski_tiles(shape: str) -> tuple[str, Vertices, list[tuple[str, Placement]]]:
        """Return the name and the vertices of the prototile of a Sierpiński shape and its scaled replacing copies."""
        if shape == 'triangle':
            height = np.sqrt(3) / 2
            corners = [(0.0, 0.0), (0.5, 0.0), (0.25, height / 2)]
            pieces: list[tuple[str, Placement]] = [
                ('triangle', {'scale': 0.5, 'translation': corner}) for corner in corners
            ]
            return 'triangle', [(0.0, 0.0), (1.0, 0.0), (0.5, height)], pieces
        if shape == 'carpet':
            cells = [(column, row) for row in range(3) for column in range(3) if (column, row) != (1, 1)]
            pieces = [('square', {'scale': 1 / 3, 'translation': (column / 3, row / 3)}) for column, row in cells]
            return 'square', [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], pieces
        error_msg = f'Unknown shape {shape!r}. Use one of {", ".join(SHAPES)}.'
        raise ValidationError(error_msg)


class KochCurveSystem(BaseSystem):
    """The Koch curve as the L-system `F → F+F--F+F` drawn by a turtle.

    Every generation replaces each segment by four segments of a third of its length, with a bump of the turning angle
    in the middle. With the angle of 60 degrees the curve keeps its endpoints at `(0, 0)` and `(1, 0)`, its length is
    `(4/3)^n` at generation `n`, and its similarity dimension is `log 4 / log 3`, about 1.262. The system has the word
    `koch`, its symbol counts `koch.F`, and its size `koch.size`.

    `simulate()` runs to time 5 in frames 1 apart by default.

    Args:
        angle:
            The turning angle of the turtle in degrees.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Prusinkiewicz and Lindenmayer 1990
        - Thurner, Hanel, and Klimek 2018
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import KochCurveSystem
        >>> KochCurveSystem().prepare().simulate(horizon=3).get_values('koch.F').tolist()
        [1.0, 4.0, 16.0, 64.0]
    """

    _horizon = np.arange(6.0)

    _topics = ('fractal', 'L-system', 'rewriting system', 'turtle')

    def __init__(
        self,
        *,
        angle: float = 60.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.angle = angle

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        bend = RewritingInteraction('bend', target='koch', laws=[ProductionLaw('F', 'F+F--F+F')])
        word = WordElement(
            'koch',
            axiom='F',
            alphabet='F+-',
            angle=self.angle,
            step=1.0,
            contraction=1 / 3,
            bounds=(-0.03, -0.05, 1.03, 0.35),
        )
        return System(self.label, elements=[word], interactions=[bend])


class CantorSetSystem(BaseSystem):
    """The Cantor set as the substitution of every interval by its two outer parts.

    Every generation keeps the first and the last part of each interval, each `ratio` of its length, and removes the
    middle. With the ratio of one third, generation `n` has `2^n` intervals of total length `(2/3)^n`, and the limit set
    has the similarity dimension `log 2 / log 3`, about 0.631. The system has the patch `cantor` and its number of
    intervals `cantor.size`.

    `simulate()` runs to time 8 in frames 1 apart by default.

    Args:
        ratio:
            The length of each kept part relative to its interval, below one half.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The ratio is not between 0 and 1/2.

    References:
        - Cantor 1883
        - Thurner, Hanel, and Klimek 2018
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import CantorSetSystem
        >>> CantorSetSystem().prepare().simulate(horizon=3).get_values('cantor.size').tolist()
        [1.0, 2.0, 4.0, 8.0]
    """

    _horizon = np.arange(9.0)

    _topics = ('fractal', 'substitution', 'rewriting system')

    def __init__(
        self,
        *,
        ratio: float = 1 / 3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.ratio = ratio

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters.

        Returns:
            system:
                The system of the Cantor set.

        Raises:
            ValidationError:
                The ratio is not between 0 and 1/2.
        """
        if not 0 < self.ratio < LARGEST_RATIO:
            error_msg = f'ratio = {self.ratio!r} must lie between 0 and 1/2.'
            raise ValidationError(error_msg)
        interval = [(0.0, 0.0), (1.0, 0.0)]
        cantor = PatchElement('cantor', prototiles={'interval': interval}, bounds=(-0.03, -0.1, 1.03, 0.1))
        removal = CantorInteraction('removal', target='cantor', ratio=self.ratio)
        return System(self.label, elements=[cantor], interactions=[removal])


class SierpinskiSubstitutionSystem(BaseSystem):
    """The Sierpiński triangle or carpet.

    The shape is the substitution of a polygon by scaled copies of itself.

    The triangle is replaced by its three corner copies of half its side, so generation `n` has `3^n` triangles of
    total area `(3/4)^n` times the first, and the gasket has the similarity dimension `log 3 / log 2`, about 1.585. The
    square is replaced by the eight copies of a third of its side around its middle, so generation `n` has `8^n`
    squares of area `(8/9)^n`, and the carpet has the dimension `log 8 / log 3`, about 1.893. The system has the patch
    `sierpinski` and its number of polygons `sierpinski.size`.

    `simulate()` runs to time 6 in frames 1 apart by default.

    Args:
        shape:
            `'triangle'` or `'carpet'`.

        filled:
            Whether the geometry visual draws the polygons as a filled image instead of outlines.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The shape is unknown.

    References:
        - Sierpiński 1915
        - Sierpiński 1916
        - Thurner, Hanel, and Klimek 2018
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.mathematics.fractals import SierpinskiSubstitutionSystem
        >>> SierpinskiSubstitutionSystem().prepare().simulate(horizon=2).get_values('sierpinski.size').tolist()
        [1.0, 3.0, 9.0]
    """

    _horizon = np.arange(7.0)

    _topics = ('fractal', 'substitution', 'rewriting system')

    def __init__(
        self,
        *,
        shape: str = 'triangle',
        filled: bool = True,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.filled = filled

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        prototile, vertices, _ = SierpinskiInteraction._get_sierpinski_tiles(self.shape)
        sierpinski = PatchElement('sierpinski', prototiles={prototile: vertices}, filled=self.filled)
        copies = SierpinskiInteraction('copies', target='sierpinski', shape=self.shape)
        return System(self.label, elements=[sierpinski], interactions=[copies])
