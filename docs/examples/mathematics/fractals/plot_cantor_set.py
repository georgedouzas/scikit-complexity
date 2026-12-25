"""
# Cantor set

The unit interval loses its open middle third, then each of the two remaining intervals loses its middle third, and so
on, as every interval is substituted by its two outer thirds at every generation.
"""

# %%
# The interval is substituted for eight generations, so the last patch holds 256 intervals of length `3^-8`. After the
# run the first seven generations are logged once more as an image of stacked bars, the first at the top, and the
# blueprint shows them as the primary view.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.rewriting import PatchElement, Substitution
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw, UpdateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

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
    """

    _law_classes = (UpdateLaw,)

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
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=context.target, update=Substitution('interval', pieces).rewrite),
        ]


class CantorSetSystem(BaseSystem):
    """The Cantor set as the substitution of every interval by its two outer parts.

    Every generation keeps the first and the last part of each interval, each `ratio` of its length, and removes the
    middle. With the ratio of one third, generation `n` has `2^n` intervals of total length `(2/3)^n`, and the limit set
    has the similarity dimension `log 2 / log 3`, about 0.631. The system has the patch `cantor` and its number of
    intervals `cantor.size`.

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
    """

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


SYSTEM = 'cantor_set'

blueprint = rrb.Blueprint(
    rrb.Spatial2DView(
        origin='/generations',
        name='generations 0 to 6',
        visual_bounds=rrb.VisualBounds2D(x_range=[-20, 749], y_range=[-20, 510]),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = CantorSetSystem().prepare().simulate(observers=[observer], horizon=8)
stack = np.zeros((490, 729, 3), dtype=np.uint8)
for generation in range(7):
    for (start, _), (end, _) in trajectory.get_structure('cantor', generation).get_segments():
        stack[70 * generation : 70 * generation + 40, round(729 * start) : round(729 * end)] = [255, 170, 40]
observer.recording_.log('generations', rr.Image(stack), static=True)
observer.recording_.flush()

# %%
# Length and box-counting dimension
# ---------------------------------
# Every generation keeps two thirds of the length, so the logarithm of the total length falls on the line
# `n log(2/3)`. Boxes of side `s` along the line count the intervals at that scale, and their number should fall as
# `s^-D` with the similarity dimension `D = log 2 / log 3`, about 0.631.

generations = trajectory.times
lengths = trajectory.get_values('cantor.length')
segments = trajectory.get_structure('cantor', 8).get_segments()
sizes = 3.0 ** -np.arange(1, 7)
counts = np.array([len(np.unique(np.floor(segments[:, 0, 0] / size + 1e-9))) for size in sizes])
dimension = np.log(2) / np.log(3)
fig, (growth, boxes) = plt.subplots(1, 2, figsize=(10, 4.5))
growth.semilogy(generations, lengths, 'o', label='total length')
growth.semilogy(generations, (2 / 3) ** generations, '--', color='black', label='(2/3)^n')
growth.set_xlabel('generation n')
growth.set_ylabel('length')
growth.set_title('Length of the Cantor set')
growth.legend()
boxes.loglog(sizes, counts, 'o', label='occupied boxes')
boxes.loglog(sizes, counts[0] * (sizes / sizes[0]) ** -dimension, '--', color='black', label='slope -log 2 / log 3')
boxes.set_xlabel('box side s')
boxes.set_ylabel('occupied boxes')
boxes.set_title(f'Box counting, D = {-np.polyfit(np.log(sizes), np.log(counts), 1)[0]:.3f}')
boxes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Cantor set has its counts, lengths, and intervals at
# every generation.

check_system(CantorSetSystem())

# Check the number and the total length of the Cantor intervals at every generation.
trajectory = CantorSetSystem().prepare().simulate(horizon=8)
generations = np.arange(9)
assert np.array_equal(trajectory.get_values('cantor.size'), 2.0**generations)
assert np.allclose(trajectory.get_values('cantor.length'), (2 / 3) ** generations, rtol=0, atol=1e-12)
with expect_error(ValidationError, 'between 0 and 1/2'):
    CantorSetSystem(ratio=0.6).prepare()

# Check the counts, the lengths, and the intervals of the Cantor set at generation 2 against literal values.
trajectory = CantorSetSystem().prepare().simulate(horizon=2)
assert trajectory.get_values('cantor.size').tolist() == [1.0, 2.0, 4.0]
np.testing.assert_allclose(
    trajectory.get_values('cantor.length').tolist(),
    [1.0, 0.6666666666666665, 0.4444444444444444],
    rtol=1e-06,
    atol=1e-12,
)
intervals = trajectory.get_structure('cantor', 2).get_segments()[:, :, 0].tolist()
expected = [
    [0.0, 0.111111111111],
    [0.222222222222, 0.333333333333],
    [0.666666666667, 0.777777777778],
    [0.888888888889, 1.0],
]
assert np.allclose(intervals, expected, rtol=0, atol=1e-11)
