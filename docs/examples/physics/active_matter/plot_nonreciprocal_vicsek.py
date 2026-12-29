"""
# Nonreciprocal Vicsek system

Two species of movers align with their own kind, and species A aligns with species B while B antialigns with A. Neither
can settle, so the two flocks chase each other: their mean headings stay a quarter turn apart and turn together, the
chiral phase of nonreciprocal matter.
"""

# %%
# Four hundred movers, half of each species, move in a periodic box of side 5 at density 16, with `J_ab = 1`,
# `J_ba = -1`, and heading noise 0.3. The observer draws the movers as points at their positions, and the blueprint
# draws them large enough to read in the gallery thumbnail.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, I, exp, oo
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import PropulsionStepInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import draw, neighbors
from skcomplex.components.spaces import BaseSpace, ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend, NumbaBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role, check_random_state


class NonreciprocalMoverElement(Element):
    """Movers with the positions `x` and the headings `theta`.

    The alignment holds whether each is of species A (0) or B (1).

    Args:
        label:
            The label of the movers.

        x:
            The positions, one row per mover or shared.

        theta:
            The headings, one per mover or shared.

        n_members:
            The number of movers, or `None` for one.

        space:
            The continuous space of the movers, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        theta: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.theta = theta


class NonreciprocalAlignmentInteraction(Interaction):
    """Vicsek alignment of two species whose couplings to each other differ.

    Every step the heading becomes the direction of `sum_j J(species_i, species_j) exp(i theta_j)` over the movers
    within `radius`, itself included, plus uniform noise of width `eta`. `J_aa` and `J_bb` align a species with itself,
    and `J_ab` and `J_ba` align A with B and B with A, so `J_ab != J_ba` makes the alignment nonreciprocal. It is a
    pair of bird species, or two kinds of robots, that chase each other.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the movers, with the positions `x` and the headings `theta`.

        eta:
            The width of the uniform noise of the heading.

        J_aa:
            The alignment of A with A.

        J_ab:
            The alignment of A with B.

        J_ba:
            The alignment of B with A.

        J_bb:
            The alignment of B with B.

        radius:
            The radius of the neighbourhood.

        species:
            The species of every mover, 0 for A or 1 for B.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        J_aa: float = 1.0,
        J_ab: float = 1.0,
        J_ba: float = 1.0,
        J_bb: float = 1.0,
        radius: Annotated[float, RealSet.open(0, oo)] = 1.0,
        species: Annotated[npt.ArrayLike, PerMember('target'), FiniteEnumeratedSet([0, 1])] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.eta = eta
        self.J_aa = J_aa
        self.J_ab = J_ab
        self.J_ba = J_ba
        self.J_bb = J_bb
        self.radius = radius
        self.species = species

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the heading alignment of the target with its species-weighted neighbours, plus noise.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        first, second = s.get_value('species'), s.get_value(f'{self.target}.other').species
        coupling = (
            s.get_value('J_aa') * (1 - first) * (1 - second)
            + s.get_value('J_ab') * (1 - first) * second
            + s.get_value('J_ba') * first * (1 - second)
            + s.get_value('J_bb') * first * second
        )
        over = Neighborhood('radius', {'radius': self.radius, 'center': True})
        direction = neighbors(
            s.get_value(f'{self.target}.other').theta,
            kind='circular-mean',
            neighborhood=over,
            weights=coupling,
        )
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.theta'),
                update=direction
                + draw(
                    'noise',
                    'uniform',
                    loc=-s.get_value('eta') / 2,
                    scale=s.get_value('eta') / 2 - (-s.get_value('eta') / 2),
                ),
            ),
        ]


def _get_heading_a(member: SimpleNamespace) -> Expression:
    """Return the heading of a member of species A, doubled.

    The doubling makes the mean over both species the mean over A. The alignment holds the species.
    """
    return 2 * (1 - member.align.species) * exp(I * member.theta)


def _get_heading_b(member: SimpleNamespace) -> Expression:
    """Return the heading of a member of species B, doubled.

    The doubling makes the mean over both species the mean over B. The alignment holds the species.
    """
    return 2 * member.align.species * exp(I * member.theta)


class NonreciprocalVicsekSystem(BaseSystem):
    """Two species of Vicsek movers in a periodic box with nonreciprocal alignment.

    The alignment of each species with the other differs between the two.

    Half the movers are species A and half species B, each aligning with its own species. With `J_ab = J_ba` the two
    species flock together. With `J_ab = -J_ba`, A aligns with B while B antialigns with A, so neither settles: the mean
    headings of the species lock at a quarter turn from each other and rotate together, the chiral phase of Fruchart et
    al. (2021), which breaks the time-reversal symmetry that reciprocal alignment keeps. The system has the group
    `movers`, the species `align.species` of every mover, and the mean headings `heading_a` and `heading_b` of the two
    species.

    Args:
        n_movers:
            The number of movers, an even number.

        size:
            The side of the periodic box.

        J_ab:
            The alignment of A with B.

        J_ba:
            The alignment of B with A.

        eta:
            The width of the uniform noise of the headings.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and headings.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Fruchart, Hanai, Littlewood, and Vitelli 2021
        - te Vrugt and Wittkowski 2024
    """

    _topics = ('active matter', 'flocking', 'nonreciprocal', 'vicsek', 'chiral phase')

    def __init__(
        self,
        *,
        n_movers: int = 400,
        size: float = 5.0,
        J_ab: float = 1.0,
        J_ba: float = -1.0,
        eta: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('heading_a', _get_heading_a, group='movers'),
            Observable('heading_b', _get_heading_b, group='movers'),
        ),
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
        self.n_movers = n_movers
        self.size = size
        self.J_ab = J_ab
        self.J_ba = J_ba
        self.eta = eta

    def _build_system(self) -> System:
        """Return the system of two species of Vicsek movers in a periodic box, aligning nonreciprocally."""
        rng = check_random_state(self.random_state)
        movers = NonreciprocalMoverElement(
            'movers',
            x=rng.uniform(0, self.size, (self.n_movers, 2)),
            theta=rng.uniform(-math.pi, math.pi, self.n_movers),
            n_members=self.n_movers,
            space=ContinuousSpace(extent=(self.size, self.size), boundary='periodic'),
        )
        alignment = NonreciprocalAlignmentInteraction(
            'align',
            target='movers',
            eta=self.eta,
            J_ab=self.J_ab,
            J_ba=self.J_ba,
            species=(np.arange(self.n_movers) % 2).astype(float),
        )
        return System(
            self.label,
            components=[movers, alignment, PropulsionStepInteraction('propulsion', target='movers', speed=0.05)],
        )


SYSTEM = 'nonreciprocal_vicsek'

box = rrb.Spatial2DView(
    origin='/movers',
    name='movers',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 5.0), y_range=(-5.0, 0.0)),
    overrides={'movers': rr.Points2D.from_fields(radii=0.06).visualizer()},
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = NonreciprocalVicsekSystem()
visuals = {'movers': ('points', {'position': 'x', 'radius': 0.06})}
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, visuals=visuals)
trajectory = (
    system.set_params(backend=NumbaBackend())
    .set_params(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=250)
)

# %%
# Chasing against flocking
# ------------------------
# With reciprocal alignment, `J_ab = J_ba = 1`, both species order in one common direction, which then stays put. With
# `J_ab = -J_ba`, the angle between the mean headings of the species should settle near a quarter turn, `pi / 2`, and
# the heading of species A should turn at a steady rate instead of settling, the signature of the chiral phase.


def headings(coupling):
    """Return the times and the mean headings of both species for a coupling `(J_ab, J_ba)`."""
    system_system = NonreciprocalVicsekSystem(J_ab=coupling[0], J_ba=coupling[1])
    run = (
        system_system.set_params(backend=NumbaBackend())
        .set_params(random_state=0)
        .prepare()
        .simulate(horizon=np.arange(301))
    )
    return run.times, run.get_values('heading_a'), run.get_values('heading_b')


fig, (relative, turning) = plt.subplots(1, 2, figsize=(10, 4))
for coupling, label in (((1.0, 1.0), 'reciprocal'), ((1.0, -1.0), 'nonreciprocal')):
    times, heading_a, heading_b = headings(coupling)
    relative.plot(times, np.abs(np.angle(heading_a * np.conj(heading_b))), label=label)
    turning.plot(times, np.unwrap(np.angle(heading_a)), label=label)
relative.axhline(np.pi / 2, color='black', linestyle='--', label='quarter turn')
relative.set_xlabel('step')
relative.set_ylabel('|angle between the mean headings of A and B|')
relative.set_title('Angle between the species')
relative.legend()
turning.set_xlabel('step')
turning.set_ylabel('unwrapped mean heading of A')
turning.set_title('Turning of species A')
turning.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Reciprocal alignment flocks both species in one direction that
# stays put, and antialignment above the chiral threshold locks them a quarter turn apart while they rotate together,
# the chiral phase of Fruchart et al. (2021).


def _species_headings(coupling):
    """Return the mean headings of species A and B of a nonreciprocal Vicsek run, one complex number per frame."""
    pair = NonreciprocalVicsekSystem(J_ab=coupling[0], J_ba=coupling[1], backend=NumbaBackend(), random_state=0)
    run = pair.prepare().simulate(horizon=np.arange(301))
    return run.get_values('heading_a'), run.get_values('heading_b')


check_system(NonreciprocalVicsekSystem())
heading_a, heading_b = _species_headings((1.0, 1.0))
assert np.abs(heading_a[-100:]).mean() > 0.9
assert np.abs(np.angle(heading_a[-100:] * np.conj(heading_b[-100:]))).mean() < 0.2
assert abs(np.unwrap(np.angle(heading_a))[-1] - np.unwrap(np.angle(heading_a))[-150]) < 0.5
heading_a, heading_b = _species_headings((1.0, -1.0))
relative = np.angle(heading_a[-100:] * np.conj(heading_b[-100:]))
assert np.abs(np.abs(relative).mean() - np.pi / 2) < 0.3
assert abs(np.unwrap(np.angle(heading_a))[-1] - np.unwrap(np.angle(heading_a))[-150]) > 20
