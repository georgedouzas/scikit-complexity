# Rewriting systems

This page grows a structure generation by generation, as an L-system grows a plant or a substitution tiling grows a
fractal. A rewriting system replaces every part of its structure in parallel at every step, so one generation rewrites every symbol
of a word or every tile of a patch at once.

## A first rewriting system

This section grows the algae of Lindenmayer, a word over the symbols `A` and `B` where every `A` becomes `AB` and every
`B` becomes `A`. A [`WordElement`](../core_components/general.md#wordelement) holds the word, and a
[`RewritingInteraction`](../core_components/general.md#rewritinginteraction) rewrites it by one
[`ProductionLaw`](../core_components/general.md#productionlaw) per rule. The system runs five generations from the axiom
`A`, the word of generation 0.

```python
from skcomplex.core.systems import System
from skcomplex.systems.general.rewriting import ProductionLaw, RewritingInteraction, WordElement

growth = RewritingInteraction('growth', target='algae', laws=[ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')])
algae = System(elements=[WordElement('algae', axiom='A')], interactions=[growth]).prepare()
trajectory = algae.simulate(horizon=5)
trajectory.get_values('algae.size').tolist(), trajectory.get_structure('algae', 5).text
```

The lengths of the words are 1, 2, 3, 5, 8, and 13, the Fibonacci numbers, and the word of generation 5 is
`ABAABABAABAAB`.

There are two kinds of rewritten element.

- A `WordElement` is a string of symbols that grows by string productions, in the style of L-systems.
- A [`PatchElement`](../core_components/general.md#patchelement) is a set of tiles that grows by affine
  substitutions.

`prepare` compiles a system of words or patches to the rewriting form, and every step is one generation.
`system.simulate(horizon=n)` records the generations `0` to `n`. The structure itself lives next to the state vector.
The states are the count of every symbol or prototile that is a word, and the size `<element>.size`.
`TrajectoryResult.get_structure(path, frame)` returns the recorded structure of a frame, which later generations do not
change.

## Words and productions

This section writes the rules of a word as productions with parameters and conditions. A word or a patch is
rewritten by the laws the interactions that bind it set, a `ProductionLaw` for every rule of a word. Strings are words
of one-character symbols, and a module, the tuple `(name, parameters)`, gives a symbol parameters, such as the length
of a segment. A word with modules is a list of strings and modules. Here an apex
`A(x)` lays down a segment `F(x)` and a new apex of half the length, as long as `x` exceeds 0.1. The ratio one half is
a parameter of the interaction, which sets its production in `_prepare`.

```python
from sage.all__sagemath_symbolics import var

from skcomplex.core.components.interactions import Interaction
from skcomplex.core.systems import System
from skcomplex.core.types import Role
from skcomplex.systems.general.rewriting import ProductionLaw, WordElement

x = var('x')


class Shrinking(Interaction):
    def __init__(self, label, *, target: Role, ratio=0.5):
        super().__init__(label)
        self.target = target
        self.ratio = ratio

    def _prepare(self, context):
        super()._prepare(context)
        successor = [('F', (x,)), ('A', (context.ratio * x,))]
        self.laws_ = [ProductionLaw(('A', (x,)), successor, condition=x > 0.1)]


word = WordElement('plant', axiom=[('A', (1.0,))], alphabet={'A': 1, 'F': 1})
plant = System(elements=[word], interactions=[Shrinking('shrinking', target='plant')]).prepare()
plant.simulate(horizon=5).get_structure('plant', 5).text
```

After five generations the word is `F(1) F(0.5) F(0.25) F(0.125) A(0.0625)`. The apex stops at 0.0625, since the
condition `x > 0.1` fails there.

A production can take several forms.

- **Stochastic.** Its probabilities sum to one per predecessor and context, and it draws from the random stream of
  the run.
- **Context-sensitive.** It depends on a left or a right context. The context skips the `ignore` symbols of the word
  and treats bracketed branches as Prusinkiewicz and Lindenmayer (1990) do. A context-sensitive production takes
  precedence over context-free productions.
- **Parametric.** It binds the parameters of the predecessor to symbols, such as `x` above. Its condition and the
  parameters of its successor are expressions of these symbols and of the parameters of the interaction, such as
  `shrinking.ratio`. Drive data of `simulate` change those parameters between generations.

A generation
that would make a word longer than `max_size` raises `RewritingError` before allocating it. The frames before it stay
recorded.

## Word geometries

This section draws a word as a curve and measures it. A `WordElement` given an `angle` is drawn as line segments in
two or three dimensions, as the turtle interpretation of L-systems does, and its keywords `step`, `contraction`,
`symbols`, `dimension`, and `heading` set the rest of the drawing. The Koch curve replaces every
segment by four segments of a third of its length, turning by 60 degrees.

```python
from skcomplex.core.analysis import scaling
from skcomplex.core.systems import System
from skcomplex.systems.general.rewriting import (
    PatchElement,
    ProductionLaw,
    RewritingInteraction,
    SubstitutionLaw,
    WordElement,
)

word = WordElement('koch', axiom='F', angle=60.0, contraction=1 / 3)
bend = RewritingInteraction('bend', target='koch', laws=[ProductionLaw('F', 'F+F--F+F')])
curve = System(elements=[word], interactions=[bend]).prepare().simulate(horizon=4).get_structure('koch', 4)
len(curve.get_segments()), round(curve.get_length(), 6)
```

After four generations the curve has 256 segments and the length 3.160494, which is `(4/3)^4`. The symbols of the
turtle have fixed meanings.

- `F` draws forward, and `f` moves forward without drawing.
- `+` and `-` turn by the angle.
- `[` and `]` push and pop a branch.
- `contraction` scales the step at every generation.

## Patches and measures

This section grows a patch of tiles and measures it as a fractal. A `PatchElement` holds tiles. Each tile is a
prototile, a segment or a polygon given in the dict `prototiles` by its name and its vertices, under an affine
placement. A [`SubstitutionLaw`](../core_components/general.md#substitutionlaw) replaces every tile of a prototile by
pieces, each placed relative to it by an affine map, the dict of the keywords `scale`, `rotation`, `translation`, and
`reflect`. The Cantor set below keeps the outer thirds of every interval.

```python continuation
interval = {'interval': [(0, 0), (1, 0)]}
thirds = [('interval', {'scale': 1 / 3}), ('interval', {'scale': 1 / 3, 'translation': (2 / 3, 0)})]
removal = RewritingInteraction('removal', target='cantor', laws=[SubstitutionLaw('interval', thirds)])
cantor = System(elements=[PatchElement('cantor', prototiles=interval)], interactions=[removal]).prepare()
trajectory = cantor.simulate(horizon=5)
trajectory.get_values('cantor.size')[-1], round(trajectory.get_values('cantor.length')[-1], 6)
```

After five generations the patch holds 32 intervals of total length 0.131687, which is `(2/3)^5`. Structures with a
geometry report `<element>.length` and `<element>.area` at every frame. They also give `get_bounds()`, and
`get_raster(resolution)`, a boolean grid that the analysis `scaling` reads. The box-counting dimension counts the boxes
of each size that the set touches, and its slope against the size on a log scale estimates the fractal dimension.

```python continuation
grid = trajectory.get_structure('cantor', 5).get_raster(729)
round(scaling(grid, kind='box-counting', kind_params={'scales': [3, 9, 27]}).exponent, 2)
```

The estimate is 0.65, close to the dimension `log 2 / log 3`, about 0.63, of the Cantor set.

The `geometry` visual logs segments and outlines as line strips, and a patch with `filled=True` as an image of its
raster. It draws within the bounds the element declares, or else within the bounds of its first tiles.
