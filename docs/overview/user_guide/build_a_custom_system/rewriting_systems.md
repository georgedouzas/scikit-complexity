# Rewriting systems

This page grows a structure generation by generation, as an L-system grows a plant or a substitution tiling grows a
fractal. A rewriting system replaces every part of its structure in parallel at every step, so one generation rewrites
every symbol of a word or every tile of a patch at once.

The core has no element for a word or a tiling. It runs the numbers of a rewriting system, such as the count of every
symbol, as a map in discrete time. The gallery shares a full recipe in the folder [`shared/general/rewriting`][folder],
which is not installed with the library. It holds the structure itself, a compiler, a solver that rewrites one
generation per step, and a visual.

## A first rewriting system

This section grows the algae of Lindenmayer, a word over the symbols `A` and `B` where every `A` becomes `AB` and every
`B` becomes `A`. The count of a symbol in the next generation is the sum of its counts in the successors, so a
[`DynamicLaw`](../core_components/laws.md#dynamiclaw) with an `update` per symbol gives the counts. The system runs five generations from
the axiom `A`, the word of generation 0, and a function of Python writes the word itself.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System

productions = {'A': 'AB', 'B': 'A'}


def grow(s):
    counts = {symbol: getattr(s.target, symbol) for symbol in productions}
    return [
        DynamicLaw(target=state, update=sum(counts[old] * new.count(symbol) for old, new in productions.items()))
        for symbol, state in counts.items()
    ]


def rewrite(word, productions, generations):
    for _ in range(generations):
        word = ''.join(productions.get(symbol, symbol) for symbol in word)
    return word


growth = Interaction('growth', roles={'target': 'algae'}, laws=grow)
algae = System(elements=[Element('algae', values={'A': 1.0, 'B': 0.0})], interactions=[growth]).prepare()
trajectory = algae.simulate(horizon=5)
sizes = trajectory.get_values('algae.A') + trajectory.get_values('algae.B')
sizes.tolist(), rewrite('A', productions, 5)
```

The lengths of the words are 1, 2, 3, 5, 8, and 13, the Fibonacci numbers, and the word of generation 5 is
`ABAABABAABAAB`.

The recipe of the gallery has two kinds of rewritten element.

- A [`WordElement`][word] is a string of symbols that grows by string productions, in the style of L-systems.
- A [`PatchElement`][patch] is a set of tiles that grows by affine substitutions.

A [`RewritingInteraction`][interaction] rewrites either by one law per rule, and every step of the run is one
generation. The states are the count of every symbol or prototile that is a word, and the size of the structure. The
structure itself lives next to the state vector, and the trajectory returns the recorded structure of every frame.

## Words and productions

This section writes the rules of a word as productions with parameters and conditions. A production replaces a symbol by
a string. A module, the tuple `(name, parameters)`, gives a symbol parameters, such as the length of a segment. Here an
apex `A(x)` lays down a segment `F(x)` and a new apex of half the length, as long as `x` exceeds 0.1. The ratio one half
is a parameter of the interaction, which sets its laws in `_prepare`. The state `x` holds the length of the apex, and
the state `stem` the total length of the segments.

```python
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.systems import System
from skcomplex.types import Role


class Shrinking(Interaction):
    def __init__(self, label, *, target: Role, ratio=0.5):
        super().__init__(label)
        self.target = target
        self.ratio = ratio

    def _prepare(self, context):
        super()._prepare(context)
        x, stem = context.target.x, context.target.stem
        self.laws_ = [
            DynamicLaw(target=x, update=where(x > 0.1, context.ratio * x, x)),
            DynamicLaw(target=stem, update=where(x > 0.1, stem + x, stem)),
        ]


apex = Element('plant', values={'x': 1.0, 'stem': 0.0})
plant = System(elements=[apex], interactions=[Shrinking('shrinking', target='plant')]).prepare()
trajectory = plant.simulate(horizon=5)
trajectory.get_values('plant.x').tolist(), float(trajectory.get_values('plant.stem')[-1])
```

After five generations the word is `F(1) F(0.5) F(0.25) F(0.125) A(0.0625)`, a stem of length 1.875 under its apex. The
apex stops at 0.0625, since the condition `x > 0.1` fails there.

A [`ProductionLaw`][production] of the gallery writes such a rule on the word itself and can take several forms.

- **Stochastic.** Its probabilities sum to one per predecessor and context, and it draws from the random stream of
  the run.
- **Context-sensitive.** It depends on a left or a right context. The context skips the `ignore` symbols of the word
  and treats bracketed branches as Prusinkiewicz and Lindenmayer (1990) do. A context-sensitive production takes
  precedence over context-free productions.
- **Parametric.** It binds the parameters of the predecessor to symbols, such as `x` above. Its condition and the
  parameters of its successor are expressions of these symbols and of the parameters of the interaction, such as
  `shrinking.ratio`. Drive data of `simulate` change those parameters between generations.

A word grows at every generation, so the element of the recipe bounds it with `max_size` and raises an error before it
allocates a longer word. The frames before it stay recorded.

## Word geometries

This section draws a word as a curve and measures it. The turtle interpretation of L-systems reads a word as line
segments, where `F` draws a step and `+` and `-` turn. The Koch curve replaces every segment by four segments of a third
of its length, turning by 60 degrees. The system holds the number and the length of the segments, and the turtle draws
the word in the complex plane.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.systems import System


def bend(s):
    return [
        DynamicLaw(target=s.target.segments, update=4 * s.target.segments),
        DynamicLaw(target=s.target.step, update=s.target.step / 3),
    ]


def draw_curve(word, step, angle):
    points, heading = [0j], 1.0 + 0j
    for symbol in word:
        if symbol == 'F':
            points.append(points[-1] + step * heading)
        else:
            heading *= np.exp(1j * np.deg2rad(angle if symbol == '+' else -angle))
    return np.array(points)


koch = Element('koch', values={'segments': 1.0, 'step': 1.0})
curve = System(elements=[koch], interactions=[Interaction('bend', roles={'target': 'koch'}, laws=bend)]).prepare()
segments, step = (curve.simulate(horizon=4).get_values(f'koch.{name}')[-1] for name in ('segments', 'step'))

word = 'F'
for _ in range(4):
    word = word.replace('F', 'F+F--F+F')
points = draw_curve(word, step, 60.0)
float(segments), round(float(np.abs(np.diff(points)).sum()), 6), round(abs(points[-1]), 6)
```

After four generations the curve has 256 segments and the length 3.160494, which is `(4/3)^4`, while its ends stay at
the distance 1. The `WordElement` of the gallery draws its word this way when it is given an `angle`, in two or three
dimensions. The symbols of its turtle have fixed meanings.

- `F` draws forward, and `f` moves forward without drawing.
- `+` and `-` turn by the angle.
- `[` and `]` push and pop a branch.
- `contraction` scales the step at every generation.

The gallery script of the [Koch curve][koch] draws it.

## Patches and measures

This section grows a patch of tiles and measures it as a fractal. A patch holds tiles, each a segment or a polygon under
an affine placement, and a substitution replaces every tile by smaller pieces. The Cantor set below keeps the outer
thirds of every interval. Its tiles are the runs of ones on a lattice of 729 sites, and generation `t` clears the middle
third of every interval, through an `update` whose value is a function of the time and the values.

```python
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import LatticeSpace
from skcomplex.systems import System


def clear_middles(t, values):
    thirds = np.arange(729) // 3 ** (5 - int(t)) % 3
    return values['cantor.kept'] * (thirds != 1)


removal = Interaction(
    'removal', roles={'target': 'cantor'}, laws=lambda s: [DynamicLaw(target=s.target.kept, update=clear_middles)]
)
interval = Element('cantor', values={'kept': np.ones(729)}, space=LatticeSpace(729, boundary='fixed'))
kept = System(elements=[interval], interactions=[removal]).prepare().simulate(horizon=5).get_values('cantor.kept')
n_intervals = int(np.sum(np.diff(kept[-1], prepend=0.0) == 1))
n_intervals, round(float(kept[-1].sum() / 729), 6)
```

After five generations the patch holds 32 intervals of total length 0.131687, which is `(2/3)^5`. The analysis `scaling`
reads the sites as a boolean grid. The box-counting dimension counts the boxes of each size that the set touches, and
its slope against the size on a log scale estimates the fractal dimension.

```python continuation
from skcomplex.analysis import scaling

round(scaling(kept[-1] > 0, kind='box-counting', kind_params={'scales': [3, 9, 27]}).exponent, 2)
```

The estimate is 0.63, the dimension `log 2 / log 3` of the Cantor set.

A [`SubstitutionLaw`][substitution] of the gallery writes the rule on the tiles themselves. It replaces every tile of a
prototile by pieces, each placed relative to it by an affine map with a scale, a rotation, a translation, and a
reflection, so it also tiles the plane. Its structures report their length and area at every frame and give the boolean
grid that `scaling` reads. The gallery scripts of the [Cantor set][cantor] and of the [Sierpinski triangle][sierpinski]
grow patches, and the [`GeometryVisual`][visual] draws them.

[folder]: https://github.com/georgedouzas/scikit-complexity/tree/main/docs/examples/shared/general/rewriting
[word]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#wordelement
[patch]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#patchelement
[interaction]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#rewritinginteraction
[production]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#productionlaw
[substitution]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#substitutionlaw
[visual]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#geometryvisual
[koch]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/fractals/plot_koch_curve.py
[cantor]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/fractals/plot_cantor_set.py
[sierpinski]: https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/mathematics/fractals/plot_sierpinski_substitution.py
