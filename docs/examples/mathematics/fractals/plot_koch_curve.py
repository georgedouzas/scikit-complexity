"""
# Koch curve

A segment grows into the Koch curve as the L-system `F → F+F--F+F` replaces every segment by four segments of a third
of its length, and a turtle that turns by 60 degrees draws each word as a curve between the same two endpoints.
"""

# %%
# The word starts as one segment and is rewritten for five generations, so the last curve has 1024 segments. The
# blueprint shows the curve at the last generation, logged once more after the run as a bright line.

import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import shapely

from shared.checks import check_system, expect_error
from shared.general.elements import NonnegativeElement
from shared.general.rewriting import (
    GeometryVisual,
    PatchElement,
    ProductionLaw,
    RewritingError,
    RewritingInteraction,
    SubstitutionLaw,
    WordElement,
)
from shared.general.rewriting._patch_structure import PatchStructure
from shared.general.rewriting._rewriting_compiler import RewritingCompiler
from shared.general.rewriting._rewriting_problem import RewritingProblem
from shared.general.rewriting._word_structure import WordStructure
from skcomplex.core.analysis import scaling
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine._utils import symbol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.problems import BaseProblem, Problem
from skcomplex.core.engine.runtime import RecorderObserver
from skcomplex.core.engine.solvers import (
    BaseSolver,
)
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.enums import FormKind
from skcomplex.core.errors import IncompatibleLawsError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class KochCurveSystem(BaseSystem):
    """The Koch curve as the L-system `F → F+F--F+F` drawn by a turtle.

    Every generation replaces each segment by four segments of a third of its length, with a bump of the turning angle
    in the middle. With the angle of 60 degrees the curve keeps its endpoints at `(0, 0)` and `(1, 0)`, its length is
    `(4/3)^n` at generation `n`, and its similarity dimension is `log 4 / log 3`, about 1.262. The system has the word
    `koch`, its symbol counts `koch.F`, and its size `koch.size`.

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
    """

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


SYSTEM = 'koch_curve'

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(
        origin='/curve',
        name='Koch curve',
        visual_bounds=rrb.VisualBounds2D(x_range=[-0.03, 1.03], y_range=[-0.35, 0.05]),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = KochCurveSystem().prepare().simulate(observers=[observer], horizon=5)
segments = trajectory.get_structure('koch', 5).get_segments()
observer.recording_.log(
    'curve',
    rr.LineStrips2D(segments * [1, -1], radii=0.004, colors=[120, 200, 255]),
    static=True,
)

observer.recording_.flush()

# %%
# Length and box-counting dimension
# ---------------------------------
# Every generation multiplies the length of the curve by 4/3, so its logarithm grows on the line `n log(4/3)`. The
# number of boxes of side `s` that the raster of the last curve touches should fall as `s^-D` with the similarity
# dimension `D = log 4 / log 3`, about 1.262, over boxes larger than its segments.

generations = trajectory.times
lengths = trajectory.get_values('koch.length')
grid = trajectory.get_structure('koch', 5).get_raster(2048)
sizes = np.array([16, 32, 64, 128, 256])
counts = np.array([grid.reshape(2048 // size, size, 2048 // size, size).any(axis=(1, 3)).sum() for size in sizes])
dimension = np.log(4) / np.log(3)
fig, (growth, boxes) = plt.subplots(1, 2, figsize=(10, 4.5))
growth.semilogy(generations, lengths, 'o', label='curve length')
growth.semilogy(generations, (4 / 3) ** generations, '--', color='black', label='(4/3)^n')
growth.set_xlabel('generation n')
growth.set_ylabel('length')
growth.set_title('Length of the Koch curve')
growth.legend()
boxes.loglog(sizes, counts, 'o', label='occupied boxes')
boxes.loglog(sizes, counts[0] * (sizes / sizes[0]) ** -dimension, '--', color='black', label='slope -log 4 / log 3')
boxes.set_xlabel('box side s (pixels)')
boxes.set_ylabel('occupied boxes')
boxes.set_title(f'Box counting, D = {-np.polyfit(np.log(sizes), np.log(counts), 1)[0]:.3f}')
boxes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Koch curve has its length and dimension at every
# generation. Then come the former tests of `shared.general.rewriting`.

check_system(KochCurveSystem())

# Check the symbols, the length, and the box-counting dimension of the Koch curve at generation 5.
trajectory = KochCurveSystem().prepare().simulate(horizon=5)
curve = trajectory.get_structure('koch', 5)
assert trajectory.get_values('koch.F')[-1] == 1024
np.testing.assert_allclose(curve.get_length(), (4 / 3) ** 5, rtol=0.0, atol=1e-12)
grid = curve.get_raster(2048)
dimension = scaling(grid, kind='box-counting', kind_params={'scales': [16, 32, 64, 128, 256]}).exponent
np.testing.assert_allclose(dimension, np.log(4) / np.log(3), rtol=0.0, atol=0.05)
assert trajectory.problem.form == FormKind.REWRITING

# Check the word, the counts, the length, and the points of the Koch curve at generation 2 against literals.
trajectory = KochCurveSystem().prepare().simulate(horizon=2)
curve = trajectory.get_structure('koch', 2)
assert curve.text == 'F+F--F+F+F+F--F+F--F+F--F+F+F+F--F+F'
assert trajectory.get_values('koch.F').tolist() == [1.0, 4.0, 16.0]
assert trajectory.get_values('koch.size').tolist() == [1.0, 8.0, 36.0]
np.testing.assert_allclose(curve.get_length(), 1.777777777777778, rtol=0.0, atol=1e-12)
np.testing.assert_allclose(curve.get_bounds(), (0.0, 0.0, 1.0, 0.28867513459481287), rtol=0.0, atol=1e-12)
segments = curve.get_segments()
assert len(segments) == 16
points = [
    [[0.111111111111, 0.0], [0.166666666667, 0.096225044865]],
    [[0.444444444444, 0.19245008973], [0.5, 0.288675134595]],
    [[0.888888888889, 0.0], [1.0, 0.0]],
]
assert np.allclose(segments[[1, 7, 15]], points, rtol=0, atol=1e-11)

# Check that the Koch curve logs one frame per generation and that its view is the primary view.
with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    recorder = RerunObserver('koch', save_path=tmp_path / 'koch.rrd', blueprint='default')
    KochCurveSystem().prepare().simulate(observers=[recorder], horizon=5)
    assert recorder.logged_frames_ == 6
    view = recorder.views_[0]
    assert isinstance(view, rrb.Spatial2DView)
    assert str(view.origin) == 'koch'
    del recorder  # The recording lies in a folder that is gone, so the gallery must not look for it.

# The former tests of `shared.general.rewriting`, its words, productions, compiler, problem, and visual.


def test_word_checks_its_maximum_size_and_geometry() -> None:
    """Test that a word rejects a maximum size that is not a positive integer and an invalid geometry."""
    for word in [
        WordElement('algae', max_size=0),
        WordElement('algae', max_size=True),
        WordElement('algae', angle=90.0, dimension=4),
    ]:
        with expect_error(RewritingError):
            word.prepare()


def test_word_is_drawn_as_its_geometry() -> None:
    """Test that a prepared word is drawn as the geometry of its letters."""
    assert WordElement('algae', axiom='A').prepare().default_visual_[0] is GeometryVisual


def test_word_is_rewritten_in_parallel() -> None:
    """Test that a word is rewritten by its productions at every step, its size growing as the Fibonacci numbers."""
    growth = RewritingInteraction('growth', target='algae', laws=[ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')])
    system = System(elements=[WordElement('algae', axiom='A')], interactions=[growth])
    trajectory = system.prepare().simulate(horizon=4)
    assert trajectory.get_values('algae.size').tolist() == [1.0, 2.0, 3.0, 5.0, 8.0]


def test_word_reads_modules_and_declared_names() -> None:
    """Test that a word mixes plain symbols and modules, keeping declared names of several characters whole."""
    alphabet = {'stem': 0, 'A': 1, '+': 0, '-': 0}
    word = WordElement('plant', axiom=['stem', ('A', (1.0,)), '+-'], alphabet=alphabet)
    structure = System(elements=[word]).prepare().simulate(horizon=0).get_structure('plant', 0)
    assert structure.get_modules() == [('stem', ()), ('A', (1.0,)), ('+', ()), ('-', ())]


def test_production_checks_its_predecessor_successor_and_probability() -> None:
    """Test that a production refuses several predecessor symbols, a module without a name, and a bad probability."""
    for law, message in [
        (ProductionLaw('AB', 'A'), 'one symbol or module'),
        (ProductionLaw('A', ['F', ('', (1.0,))]), 'successor of a production has the module'),
        (ProductionLaw('A', 'B', probability=2.0), r'in \[0, 1\]'),
    ]:
        with expect_error(RewritingError, message):
            law._check()


def test_production_takes_a_module_as_predecessor() -> None:
    """Test that a module, a pair of a name and a tuple of parameters, is one predecessor."""
    law = ProductionLaw(('A', (1.0,)), [('F', (1.0,)), 'A'])
    law._check()
    assert law._get_value({}) == [('F', (1.0,)), 'A']


def test_prepare_sets_the_productions_for_the_word() -> None:
    """Test that the interaction prepared on the namespace of a word sets the productions it is given."""
    laws = [ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')]
    interaction = RewritingInteraction('growth', target='algae', laws=laws).prepare(SimpleNamespace(target=None))
    assert interaction.laws_ == laws


def test_prepare_rejects_a_law_that_rewrites_nothing() -> None:
    """Test that a law that is neither a production nor a substitution is rejected."""
    with expect_error(RewritingError, 'ProductionLaw or SubstitutionLaw'):
        RewritingInteraction('growth', target='algae', laws=[RateLaw(1, 1)]).prepare()


def test_simulate_rewrites_two_words_by_their_own_interactions() -> None:
    """Test that each word is rewritten only by the interaction that binds it."""
    system = System(
        elements=[WordElement('algae', axiom='A'), WordElement('morse', axiom='0')],
        interactions=[
            RewritingInteraction('growth', target='algae', laws=[ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')]),
            RewritingInteraction('doubling', target='morse', laws=[ProductionLaw('0', '01'), ProductionLaw('1', '10')]),
        ],
    )
    trajectory = system.prepare().simulate(horizon=3)
    assert trajectory.get_structure('algae', 3).text == 'ABAAB'
    assert trajectory.get_structure('morse', 3).text == '01101001'


def test_rewriting_problem_is_a_base_problem_and_not_the_compilers() -> None:
    """Test that a rewriting problem derives from the problem base alone."""
    assert issubclass(RewritingProblem, BaseProblem)
    assert not issubclass(RewritingProblem, Problem)


def _views(system):
    """Return the view classes of the geometry visual of the first element of a system."""
    problem = RewritingCompiler().prepare(system).apply().problem_
    return [type(view) for view in GeometryVisual(path=problem.elements[0].path).prepare(problem).views_]


def test_views_and_logs_of_word_geometries() -> None:
    """Test the views of a 3D word geometry, an unbounded word, and a word without a geometry, and the logs."""
    with tempfile.TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        branching = RewritingInteraction('branching', target='tree', laws=[ProductionLaw('F', 'F[&F][/^F]')])
        tree = System(
            elements=[WordElement('tree', axiom='F', angle=30.0, dimension=3)],
            interactions=[branching],
        )
        plain = System(elements=[WordElement('word', axiom='F', angle=90.0)])
        bare = System(elements=[WordElement('bare', axiom='F')])
        assert _views(tree) == [rrb.Spatial3DView, rrb.TimeSeriesView]
        assert _views(plain) == [rrb.Spatial2DView, rrb.TimeSeriesView]
        assert _views(bare) == [rrb.TimeSeriesView]
        for name, system in [('tree', tree), ('plain', plain)]:
            observer = RerunObserver(name, save_path=tmp_path / f'{name}.rrd', blueprint='default')
            system.prepare().simulate(observers=[observer], horizon=2)
            assert observer.logged_frames_ == 3


X = symbol('x')


class GrowthInteraction(Interaction):
    """Parametric production `A(x) → F(x) A(x·R)` while `x > 0.1`."""

    def __init__(self, label: str, *, target: Role, R: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.R = R

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the production."""
        super()._prepare(context)
        production = ProductionLaw(
            ('A', (X,)),
            [('F', (X,)), ('A', (X * context.R,))],
            condition=X > 0.1,
        )
        self.laws_ = [production]


def _rewritten(element, rules=()):
    """Return the system of a word or a patch rewritten by the given laws."""
    rewriting = RewritingInteraction('rules', target=element.label, laws=list(rules))
    return System(elements=[element], interactions=[rewriting])


def _algae(label='algae', axiom='A'):
    """Return the L-system of the algae of Lindenmayer."""
    return _rewritten(WordElement(label, axiom=axiom), [ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')])


def _fibonacci():
    """Return the L-system of the algae of Lindenmayer on the word `word`."""
    return _algae('word')


def _simulate(system, horizon, random_state=None, **settings):
    """Return the trajectory of a system seeded, prepared and simulated."""
    return system.set_params(random_state=random_state).prepare().simulate(horizon, **settings)


def test_generations_as_steps() -> None:
    """Test that an L-system compiles to the rewriting form and rewrites once per frame."""
    system = _fibonacci()
    assert RewritingCompiler().prepare(system).apply().problem_.form == FormKind.REWRITING
    trajectory = _simulate(system, horizon=5)
    assert trajectory.times.tolist() == [0, 1, 2, 3, 4, 5]
    assert trajectory.get_values('word.size').tolist() == [1, 2, 3, 5, 8, 13]


def test_fractional_generation() -> None:
    """Test that a fractional step is refused."""
    with expect_error(ValidationError, r'0\.5, which is not a whole step'):
        _simulate(_fibonacci(), horizon=np.arange(5) * 0.5)


def test_parikh_vector() -> None:
    """Test that the symbol counts are consecutive Fibonacci numbers whose sum is the size."""
    trajectory = _simulate(_fibonacci(), horizon=10)
    a, b = trajectory.get_values('word.A'), trajectory.get_values('word.B')
    assert np.array_equal(a[:-1], b[1:])
    assert np.array_equal(a[2:], a[1:-1] + a[:-2])
    assert np.array_equal(trajectory.get_values('word.size'), a + b)


def test_stochastic_choice() -> None:
    """Test that stochastic productions are chosen by their probabilities and reproduced by the seed."""
    system = _rewritten(
        WordElement('word', axiom='F' * 10000, alphabet='F+'),
        [ProductionLaw('F', 'F+F', probability=0.3), ProductionLaw('F', 'F', probability=0.7)],
    )
    first = _simulate(system, random_state=3, horizon=1)
    second = _simulate(system, random_state=3, horizon=1)
    share = first.get_structure('word', 1).count('+') / 10000
    assert np.allclose(share, 0.3, rtol=0, atol=0.015)
    assert np.array_equal(first.get_structure('word', 1).codes, second.get_structure('word', 1).codes)


def test_probabilities_that_do_not_sum_to_one() -> None:
    """Test that stochastic probabilities that sum to 0.9 are refused with the symbol and the sum."""
    system = _rewritten(
        WordElement('word', axiom='F'),
        [ProductionLaw('F', 'FF', probability=0.4), ProductionLaw('F', 'F', probability=0.5)],
    )
    with expect_error(RewritingError, r"of 'F' in word 'word' have probabilities that sum to 0\.9"):
        RewritingCompiler().prepare(system).apply()


def test_context_with_ignored_symbols() -> None:
    """Test a left context that skips an ignored symbol."""
    system = _rewritten(WordElement('word', axiom='BAA+A', ignore='+'), [ProductionLaw('A', 'B', left='B')])
    trajectory = _simulate(system, horizon=3)
    assert [trajectory.get_structure('word', frame).text for frame in range(1, 4)] == ['BBA+A', 'BBB+A', 'BBB+B']


def test_bracketed_contexts() -> None:
    """Test that contexts follow branches: a branch sees its parent on the left, and the right skips branches."""
    system = _rewritten(
        WordElement('word', axiom='AB[C]D[E]'),
        [
            ProductionLaw('C', 'X', left='B'),
            ProductionLaw('B', 'Y', right='D'),
            ProductionLaw('D', 'Z', left='B'),
            ProductionLaw('E', 'W', right='F'),
        ],
    )
    trajectory = _simulate(system, horizon=1)
    assert trajectory.get_structure('word', 1).text == 'AY[X]Z[E]'


def test_context_takes_precedence() -> None:
    """Test that a context-sensitive production wins over a context-free one of the same symbol."""
    system = _rewritten(WordElement('word', axiom='BAA'), [ProductionLaw('A', 'C'), ProductionLaw('A', 'B', left='B')])
    assert _simulate(system, horizon=1).get_structure('word', 1).text == 'BBC'


def test_parametric_growth() -> None:
    """Test parametric productions with a condition and successor parameters of a system parameter."""
    word = WordElement('plant', axiom=[('A', (1.0,))], alphabet={'A': 1, 'F': 1})
    system = System(elements=[word], interactions=[GrowthInteraction('growth', target='plant')])
    trajectory = _simulate(system, horizon=6)
    assert trajectory.get_structure('plant', 5).text == 'F(1) F(0.5) F(0.25) F(0.125) A(0.0625)'
    assert trajectory.get_structure('plant', 6).text == trajectory.get_structure('plant', 5).text
    assert trajectory.get_values('growth.R')[0] == 0.5
    assert trajectory.get_structure('plant', 1).get_modules()[1] == ('A', (0.5,))


def test_parameter_change_between_generations() -> None:
    """Test that a production parameter changed by a schedule applies from the next generation."""
    word = WordElement('plant', axiom=[('A', (1.0,))], alphabet={'A': 1, 'F': 1})
    system = System(elements=[word], interactions=[GrowthInteraction('growth', target='plant')])
    trajectory = _simulate(system, 1, data={'growth.R': 0.25})
    assert trajectory.get_structure('plant', 1).text == 'F(1) A(0.25)'


def test_exponential_growth_stopped() -> None:
    """Test that the size guard raises before the generation that exceeds it and keeps the earlier frames."""
    system = _rewritten(WordElement('koch', axiom='F', max_size=10**5), [ProductionLaw('F', 'F+F--F+F')])
    recorder = RecorderObserver()
    with expect_error(RewritingError, "Word 'koch' would reach 152916 symbols at generation 8"):
        _simulate(system, observers=[recorder], horizon=10)
    assert len(recorder.trajectory_.times) == 8


def test_benchmark_of_a_large_word() -> None:
    """Test that one generation of a word of a million symbols takes under 1 s on a loaded machine."""
    system = _rewritten(WordElement('koch', axiom='F', alphabet='F+-'), [ProductionLaw('F', 'F+F--F+F')])
    problem = RewritingCompiler().prepare(system).apply().problem_
    compiled = problem.rewriting[0]
    word = WordStructure(tuple(compiled.names_), np.zeros(10**6, dtype=np.int64), np.zeros((10**6, 0)), 0)
    start = time.perf_counter()
    rewritten = compiled._rewrite(word, problem.initial_parameters, np.random.default_rng(0))
    assert time.perf_counter() - start < 1.0
    assert rewritten.parts == 8 * 10**6


def test_malformed_systems() -> None:
    """Test the errors of unknown symbols, non-symbol predecessor parameters, mixed laws, and wrong targets."""
    system = _rewritten(WordElement('word', axiom='A', alphabet='A'), [ProductionLaw('A', 'AB')])
    with expect_error(RewritingError, 'not in its alphabet'):
        RewritingCompiler().prepare(system).apply()
    system = _rewritten(
        WordElement('word', axiom=[('A', (1.0,))]),
        [ProductionLaw(('A', (1.0,)), 'A')],
    )
    with expect_error(RewritingError, 'distinct symbols'):
        RewritingCompiler().prepare(system).apply()
    system = _rewritten(
        WordElement('word', axiom=[('A', (1.0,))]),
        [ProductionLaw(('A', (X,)), [('A', (X * symbol('q'),))])],
    )
    with expect_error(RewritingError, 'neither a parameter'):
        RewritingCompiler().prepare(system).apply()
    system = System(elements=[WordElement('word', axiom='A'), NonnegativeElement('rabbits')])
    with expect_error(IncompatibleLawsError, 'takes no part in rewriting'):
        RewritingCompiler().prepare(system).apply()
    system = System(
        elements=[WordElement('word', axiom='A')],
        interactions=[RewritingInteraction('rules', target='plant')],
    )
    with expect_error(IncompatibleLawsError, 'binds plant'):
        RewritingCompiler().prepare(system).apply()
    system = _rewritten(WordElement('word', axiom='A'), [SubstitutionLaw('A', [])])
    with expect_error(RewritingError, 'rewritten by ProductionLaws'):
        RewritingCompiler().prepare(system).apply()


def test_koch_curve_length() -> None:
    """Test the word geometry of the Koch L-system at generation 4."""
    system = _rewritten(
        WordElement('koch', axiom='F', angle=60.0, contraction=1 / 3),
        [ProductionLaw('F', 'F+F--F+F')],
    )
    trajectory = _simulate(system, horizon=4)
    curve = trajectory.get_structure('koch', 4)
    segments = curve.get_segments()
    assert segments.shape == (256, 2, 2)
    assert np.allclose(curve.get_length(), (4 / 3) ** 4, rtol=0, atol=1e-12)
    assert np.allclose(segments[0, 0], [0, 0], atol=1e-12)
    assert np.allclose(segments[-1, 1], [1, 0], atol=1e-12)
    assert np.allclose(trajectory.get_values('koch.length')[-1], (4 / 3) ** 4, rtol=0, atol=1e-12)


def test_branches_return() -> None:
    """Test that a popped branch returns the cursor to where the branch began."""
    curve = _simulate(System(elements=[WordElement('plant', axiom='F[+F]F', angle=90.0)]), horizon=0)
    segments = curve.get_structure('plant', 0).get_segments()
    assert len(segments) == 3
    assert np.allclose(segments[2, 0], segments[1, 0])
    assert np.allclose(segments[1, 1], [1, 1])
    assert curve.get_structure('plant', 0).depths.tolist() == [0, 1, 0]


def test_three_dimensional_word_geometry() -> None:
    """Test that pitching up and rolling move the cursor out of the plane."""
    word = WordElement('plant', axiom='F&F/+F', angle=90.0, dimension=3)
    curve = _simulate(System(elements=[word]), horizon=0)
    segments = curve.get_structure('plant', 0).get_segments()
    assert segments.shape == (3, 2, 3)
    assert np.allclose(segments[1, 1], [1, 0, -1])
    assert np.allclose(curve.get_structure('plant', 0).get_length(), 3.0, rtol=1e-6, atol=1e-12)


def test_module_parameters_override_the_word_geometry() -> None:
    """Test that a module's first parameter overrides the step of a move and the angle of a turn."""
    word = WordElement(
        'plant',
        axiom=[('F', (2.0,)), ('+', (90.0,)), ('F', (1.0,))],
        angle=10.0,
    )
    segments = _simulate(System(elements=[word]), horizon=0).get_structure('plant', 0).get_segments()
    assert np.allclose(segments[1], [[2, 0], [2, 1]])


def test_word_geometry_errors() -> None:
    """Test that unknown actions, bad dimensions, and drawing settings without an angle are refused."""
    for word, message in [
        (WordElement('word', angle=90.0, symbols={'G': 'jump'}), "Unknown action 'jump' of the key 'G'"),
        (WordElement('word', angle=90.0, dimension=4), 'has the dimension 4'),
        (WordElement('word', step=2.0), "sets 'step' but no angle"),
    ]:
        with expect_error(RewritingError, message):
            word.prepare()


def _cantor(generations):
    """Return the trajectory of the Cantor substitution."""
    interval = {'interval': [(0, 0), (1, 0)]}
    rule = SubstitutionLaw(
        'interval',
        [('interval', {'scale': 1 / 3}), ('interval', {'scale': 1 / 3, 'translation': (2 / 3, 0)})],
    )
    return _simulate(_rewritten(PatchElement('cantor', prototiles=interval), [rule]), horizon=generations)


def test_cantor_intervals() -> None:
    """Test the intervals of the Cantor substitution after 5 generations."""
    patch = _cantor(5).get_structure('cantor', 5)
    assert patch.parts == 32
    assert np.allclose(patch.get_length(), (2 / 3) ** 5, rtol=0, atol=1e-12)
    lefts = np.sort(patch.get_segments()[:, 0, 0])
    expected = sorted(
        sum(digit * 3.0 ** -(place + 1) for place, digit in enumerate(digits)) for digits in np.ndindex(*(2,) * 5)
    )
    assert np.allclose(lefts, [value * 2 for value in expected], atol=1e-12)


def test_structure_of_a_generation() -> None:
    """Test that a recorded structure is a copy that later generations do not change."""
    trajectory = _cantor(4)
    patch = trajectory.get_structure('cantor', 2)
    assert isinstance(patch, PatchStructure)
    assert patch.parts == 4
    assert not patch.matrices.flags.writeable
    assert np.allclose(patch.get_length(), 4 / 9, rtol=1e-6, atol=1e-12)


def test_unknown_element() -> None:
    """Test that asking for a structure that is not a rewritten element lists the rewritten elements."""
    with expect_error(KeyError, 'The rewritten elements of the system are: cantor'):
        _cantor(1).get_structure('other', 0)


def _sierpinski(generations):
    """Return the trajectory of the Sierpiński triangle."""
    height = np.sqrt(3) / 2
    triangle = {'triangle': [(0, 0), (1, 0), (0.5, height)]}
    corners = [(0, 0), (0.5, 0), (0.25, height / 2)]
    rule = SubstitutionLaw('triangle', [('triangle', {'scale': 0.5, 'translation': corner}) for corner in corners])
    return _simulate(_rewritten(PatchElement('gasket', prototiles=triangle), [rule]), horizon=generations)


def test_sierpinski_triangle_area() -> None:
    """Test the area of the Sierpiński triangle after 6 generations."""
    trajectory = _sierpinski(6)
    patch = trajectory.get_structure('gasket', 6)
    assert patch.parts == 729
    assert np.allclose(patch.get_area(), 0.75**6 * np.sqrt(3) / 4, rtol=0, atol=1e-12)
    assert trajectory.get_values('gasket.triangle')[-1] == 729


def test_gasket_box_counting() -> None:
    """Test the box-counting dimension of the raster of the Sierpiński triangle at generation 8."""
    grid = _sierpinski(8).get_structure('gasket', 8).get_raster(1024)
    boxes = scaling(grid, kind='box-counting', kind_params={'scales': [4, 8, 16, 32, 64, 128]})
    assert np.allclose(boxes.exponent, np.log(3) / np.log(2), rtol=0, atol=0.05)


def test_measures_and_raster_errors() -> None:
    """Test the bounds, the number of parts, and the refused resolutions."""
    patch = _sierpinski(1).get_structure('gasket', 1)
    assert patch.parts == 3
    assert np.allclose(patch.get_bounds(), (0, 0, 1, np.sqrt(3) / 2), rtol=1e-6, atol=1e-12)
    with expect_error(ValidationError, 'positive integer'):
        patch.get_raster(0)


def test_chair_tiling_covers_its_chair() -> None:
    """Test that the chair substitution tiles the chair it starts from without overlap."""
    chair = {'chair': [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]}
    pieces = [
        ('chair', {'scale': 0.5}),
        ('chair', {'scale': 0.5, 'translation': (0.5, 0.5)}),
        ('chair', {'scale': 0.5, 'rotation': 90, 'translation': (2, 0)}),
        ('chair', {'scale': 0.5, 'rotation': -90, 'translation': (0, 2)}),
    ]
    trajectory = _simulate(
        _rewritten(PatchElement('chairs', prototiles=chair), [SubstitutionLaw('chair', pieces)]),
        horizon=3,
    )
    patch = trajectory.get_structure('chairs', 3)
    assert patch.parts == 64
    union = shapely.union_all(patch.get_geometry())
    assert np.allclose(
        shapely.symmetric_difference(union, shapely.Polygon(chair['chair'])).area,
        0.0,
        rtol=0,
        atol=1e-9,
    )
    assert np.allclose(patch.get_area(), 3.0, rtol=0, atol=1e-9)


def test_unsubstituted_tiles_are_kept_and_named_errors() -> None:
    """Test that tiles without substitution are kept, and unknown prototiles are refused."""
    square = {'square': [(0, 0), (1, 0), (1, 1), (0, 1)]}
    dot = {'dot': [(0, 0), (0.1, 0)]}
    rule = SubstitutionLaw('square', [('square', {'scale': 0.5}), ('dot', {})])
    trajectory = _simulate(_rewritten(PatchElement('patch', prototiles={**square, **dot}), [rule]), horizon=2)
    assert trajectory.get_values('patch.dot').tolist() == [0, 1, 2]
    system = _rewritten(PatchElement('patch', prototiles={**square, **dot}), [SubstitutionLaw('circle', [])])
    with expect_error(RewritingError, 'not one of'):
        RewritingCompiler().prepare(system).apply()
    system = _rewritten(PatchElement('patch', prototiles={**square, **dot}), [rule, rule])
    with expect_error(RewritingError, 'two substitutions'):
        RewritingCompiler().prepare(system).apply()
    with expect_error(RewritingError, 'at least one prototile'):
        RewritingCompiler().prepare(_rewritten(PatchElement('empty'))).apply()


def test_rewriting_compiler_reports_a_classical_system() -> None:
    """Test that the rewriting compiler accepts a system of words and reports a classical one."""
    compiler = RewritingCompiler()
    assert compiler.prepare(System(elements=[WordElement('algae', axiom='A')])).report_.ok
    assert not compiler.prepare(System(elements=[NonnegativeElement('rabbits', x=10)])).report_.ok


def test_rewriting_compiler_runs_the_problem() -> None:
    """Test that the prepared rewriting compiler sets the rewriting problem when run."""
    words = System(elements=[WordElement('algae', axiom='A')])
    problem = RewritingCompiler().prepare(words).apply().problem_
    assert problem.form == FormKind.REWRITING


def test_snapshot_reaches_the_trajectory_as_structures() -> None:
    """Test that the rewriter hands its structures to the run, which records them in the trajectory."""
    trajectory = _simulate(_algae(), horizon=2)
    assert trajectory.get_structure('algae', 2).parts == 3


def test_rule_of_a_word() -> None:
    """Test that a word rewrites itself by the productions it returns."""
    trajectory = _simulate(_algae(), horizon=5)
    assert trajectory.get_structure('algae', 5).text == 'ABAABABAABAAB'


def test_words_reference_values() -> None:
    """Test the words of the algae, of a seeded stochastic system, and of a context-sensitive system."""
    algae = _simulate(
        _rewritten(WordElement('word', axiom='A'), [ProductionLaw('A', 'AB'), ProductionLaw('B', 'A')]),
        7,
    )
    assert algae.get_values('word.size').tolist() == [1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0]
    assert algae.get_structure('word', 7).text == 'ABAABABAABAABABAABABAABAABABAABAAB'
    rules = [ProductionLaw('F', 'F+F', probability=0.3), ProductionLaw('F', 'F-F', probability=0.7)]
    stochastic = _simulate(_rewritten(WordElement('word', axiom='F', alphabet='F+-'), rules), 4, random_state=3)
    assert stochastic.get_structure('word', 4).text == 'F+F+F+F-F-F+F+F-F+F-F+F-F-F-F-F'
    rules = [ProductionLaw('a', 'b', left='b'), ProductionLaw('b', 'a')]
    moving = _simulate(_rewritten(WordElement('word', axiom='baaa'), rules), 3)
    assert [moving.get_structure('word', step).text for step in range(4)] == ['baaa', 'abaa', 'aaba', 'aaab']


def test_three_dimensional_geometry_reference_values() -> None:
    """Test the points and the branch depths of a branching word in three dimensions against literal values."""
    rules = [ProductionLaw('F', 'F[&F][/^F]')]
    tree = WordElement('tree', axiom='F', alphabet='F&^/\\[]', angle=30.0, dimension=3, contraction=0.5)
    word = _rewritten(tree, rules)
    trajectory = _simulate(word, 1)
    structure = trajectory.get_structure('tree', 1)
    points = [
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        [[0.5, 0.0, 0.0], [0.933012702, 0.0, -0.25]],
        [[0.5, 0.0, 0.0], [0.933012702, 0.125, 0.216506351]],
    ]
    assert trajectory.get_values('tree.size').tolist() == [1.0, 10.0]
    assert np.allclose(structure.get_segments(), points, rtol=0, atol=1e-9)
    assert structure.depths.tolist() == [0, 1, 1]


test_word_checks_its_maximum_size_and_geometry()
test_word_is_drawn_as_its_geometry()
test_word_is_rewritten_in_parallel()
test_word_reads_modules_and_declared_names()
test_production_checks_its_predecessor_successor_and_probability()
test_production_takes_a_module_as_predecessor()
test_prepare_sets_the_productions_for_the_word()
test_prepare_rejects_a_law_that_rewrites_nothing()
test_simulate_rewrites_two_words_by_their_own_interactions()
test_rewriting_problem_is_a_base_problem_and_not_the_compilers()
test_views_and_logs_of_word_geometries()
test_generations_as_steps()
test_fractional_generation()
test_parikh_vector()
test_stochastic_choice()
test_probabilities_that_do_not_sum_to_one()
test_context_with_ignored_symbols()
test_bracketed_contexts()
test_context_takes_precedence()
test_parametric_growth()
test_parameter_change_between_generations()
test_exponential_growth_stopped()
test_benchmark_of_a_large_word()
test_malformed_systems()
test_koch_curve_length()
test_branches_return()
test_three_dimensional_word_geometry()
test_module_parameters_override_the_word_geometry()
test_word_geometry_errors()
test_cantor_intervals()
test_structure_of_a_generation()
test_unknown_element()
test_sierpinski_triangle_area()
test_gasket_box_counting()
test_measures_and_raster_errors()
test_chair_tiling_covers_its_chair()
test_unsubstituted_tiles_are_kept_and_named_errors()
test_rewriting_compiler_reports_a_classical_system()
test_rewriting_compiler_runs_the_problem()
test_snapshot_reaches_the_trajectory_as_structures()
test_rule_of_a_word()
test_words_reference_values()
test_three_dimensional_geometry_reference_values()
