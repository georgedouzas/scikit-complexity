"""Define the element that holds a word of symbols that productions rewrite."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace
from ....core.engine.compile import BaseCompiler
from ....core.errors import RewritingError
from . import _rewriting_compiler
from ._geometry_visual import GeometryVisual
from .types import Letters

TURTLE_SYMBOLS = {
    'F': 'draw',
    'f': 'move',
    '+': 'left',
    '-': 'right',
    '|': 'reverse',
    '[': 'push',
    ']': 'pop',
    '&': 'pitch_down',
    '^': 'pitch_up',
    '\\': 'roll_left',
    '/': 'roll_right',
}
DIMENSIONS = (2, 3)
GEOMETRY_DEFAULTS = {'step': 1.0, 'contraction': 1.0, 'symbols': None, 'dimension': 2, 'heading': 0.0}


class WordElement(Element):
    r"""An element that holds a word of symbols that productions rewrite in parallel.

    A word is a string of modules, symbols that may carry parameters. At each step every symbol is replaced at once by
    the word its `ProductionLaw` gives, as in an L-system, the grammar that Lindenmayer introduced to describe the
    growth of plants. An interaction that binds the word sets these laws, such as a `RewritingInteraction`. The states
    of the word are the count of each symbol whose name is made of letters, digits, and underscores, and the length
    `size` of the word.

    A word with an `angle` is drawn as line segments, as a turtle walks it. Symbols mean `draw` (forward with a
    segment), `move` (forward without one), `left` and `right` (turn by the angle), `reverse` (turn by 180 degrees),
    `push` and `pop` (save and restore the position and heading), and in three dimensions `pitch_down`, `pitch_up`,
    `roll_left`, and `roll_right`. This is the turtle interpretation of Prusinkiewicz and Lindenmayer (1990), whose
    symbols are the default meanings of `TURTLE_SYMBOLS`: `F`, `f`, `+`, `-`, `|`, `[`, `]`, `&`, `^`, `\`, and `/`. A
    module's first parameter overrides the step of a move or the angle of a turn.

    Unlike `PatchElement`, which rewrites shapes, it rewrites a string, which it can draw as line segments. Choose it
    when a model grows by rewriting symbols, such as a branching plant or a fractal curve.

    It appears in many fields. Lindenmayer modelled the growth of algae with it in biology, the Thue-Morse sequence of
    symbolic dynamics in computer science is a word, and the Koch curve of mathematics is a word drawn as line segments.

    Args:
        label:
            The name of the word, such as `'algae'`.

        axiom:
            The word at the start, such as `'A'`, a string of one-character symbols, a module `(name, parameters)`
            such as `('A', (1.0,))`, or a list of both.

        alphabet:
            The symbols, as a string of one-character symbols or a mapping from each name to its number of parameters,
            or `None` to read them from the axiom and the productions.

        ignore:
            The symbols that a production skips when it reads the neighbours of a symbol, such as `'+-'` for turns.

        angle:
            The turning angle of the drawing in degrees, or `None` for no drawing.

        step:
            The step of the drawing at generation 0.

        contraction:
            The factor the step is multiplied by at every generation.

        symbols:
            Meanings of symbols that replace or extend the default ones of `TURTLE_SYMBOLS`.

        dimension:
            The dimension of the drawing, 2 or 3.

        heading:
            The initial heading of a drawing in two dimensions, in degrees from the x axis.

        max_size:
            The largest word one step may produce, which guards memory.

        bounds:
            The box `(xmin, ymin, xmax, ymax)` that the drawing shows, or `None` to fit the data.

    Examples:
        In Lindenmayer's algae `A` becomes `AB` and `B` becomes `A`, so the length of the word runs through the
        Fibonacci numbers.

        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.general.rewriting import ProductionLaw, RewritingInteraction, WordElement
        >>> laws = [ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')]
        >>> growth = RewritingInteraction('growth', target='algae', laws=laws)
        >>> system = System(elements=[WordElement('algae', axiom='A')], interactions=[growth], until=5)
        >>> system.prepare().simulate().get_values('algae.size').tolist()
        [1.0, 2.0, 3.0, 5.0, 8.0, 13.0]
    """

    _visual = (GeometryVisual, {})

    def __init__(
        self,
        label: str,
        axiom: Letters = '',
        *,
        alphabet: str | Mapping[str, int] | None = None,
        ignore: str | Sequence[str] = '',
        angle: float | None = None,
        step: float = 1.0,
        contraction: float = 1.0,
        symbols: Mapping[str, str] | None = None,
        dimension: int = 2,
        heading: float = 0.0,
        max_size: int = 10_000_000,
        bounds: Sequence[float] | None = None,
    ) -> None:
        super().__init__(label)
        self.axiom = axiom
        self.alphabet = alphabet
        self.ignore = ignore
        self.angle = angle
        self.step = step
        self.contraction = contraction
        self.symbols = symbols
        self.dimension = dimension
        self.heading = heading
        self.max_size = max_size
        self.bounds = bounds

    def _prepare(self, context: BaseSpace | None = None) -> None:
        """Check the drawing and the maximum size of the word.

        Args:
            context:
                The space the element inherits from its system, which the element does not read.
        """
        super()._prepare(context)
        self._check_drawing()
        if isinstance(self.max_size, bool) or not isinstance(self.max_size, int) or self.max_size < 1:
            error_msg = f'The maximum size of {self.label} must be a positive integer, but it is {self.max_size!r}.'
            raise RewritingError(error_msg)

    def _check_drawing(self) -> None:
        """Raise an error for bad drawing settings.

        They are a setting given without an angle, a meaning that is no action, or a dimension not 2 or 3.

        Raises:
            RewritingError:
                A drawing setting is given without an angle, a meaning of `symbols` is not an action, or the dimension
                is neither 2 nor 3.
        """
        if self.angle is None:
            params = self.get_params(deep=False)
            given = [name for name, default in GEOMETRY_DEFAULTS.items() if params[name] != default]
            if given:
                error_msg = (
                    f'The word {self.label!r} sets {given[0]!r} but no angle, so it is not drawn. Give an angle to '
                    'draw it.'
                )
                raise RewritingError(error_msg)
            return
        actions = set(TURTLE_SYMBOLS.values())
        for key, meaning in (self.symbols or {}).items():
            if meaning not in actions:
                error_msg = (
                    f'Unknown action {meaning!r} of the key {key!r} in the symbols of the word {self.label!r}. Use one '
                    f'of {", ".join(sorted(actions))}.'
                )
                raise RewritingError(error_msg)
        if self.dimension not in DIMENSIONS:
            error_msg = f'The word {self.label!r} has the dimension {self.dimension!r}. Use one of {DIMENSIONS}.'
            raise RewritingError(error_msg)

    def _get_compiler(self) -> BaseCompiler:
        """Return the rewriting compiler, which compiles words and patches."""
        return _rewriting_compiler.RewritingCompiler()
