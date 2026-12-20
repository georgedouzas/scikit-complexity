"""
# Enskog dense gas

Disks of a finite size collide more often than point particles at the same density, because their neighbours crowd
around them. The local Enskog equation adds this to the Boltzmann equation by multiplying the collision frequency at
every position by Henderson's contact value `(1 - 7 c / 16) / (1 - c)^2` of the pair correlation, at the local area
fraction `c`. The chart shows a density wave along a periodic line in a dense gas, which fades, vanishes, and returns
as a sound wave.
"""

# %%
# The example builds `EnskogSystem` with disks of diameter 0.8 at the Knudsen number 0.2 of the dilute gas,
# 16 positions, and 16 points on each velocity axis. The stepper is the registered Strang splitting of semi-Lagrangian
# streaming and of collisions advanced by RK4. The observable `density_wave` is the component of wave number 1 of the
# density over position, computed at every frame of 0.1 up to `t = 5.5`, and the default blueprint shows the observables
# first.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system, expect_error
from shared.general.elements import NonnegativeElement
from shared.general.kinetics import EncounterInteraction
from shared.physics.fields import AdvectionInteraction
from shared.physics.kinetic_equations import KINETIC_SOLVER, VELOCITY_AXES, BoltzmannEquationSystem
from skcomplex.core.components.laws.utils import coordinate, moment
from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver, SemiLagrangianSolver, StrangSplittingSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class EnskogSystem(BaseSystem):
    """The local Enskog equation.

    It is the Boltzmann equation with the contact value of the pair correlation of disks.

    The collision frequency is multiplied at every position by Henderson's contact value `(1 - 7 c / 16) / (1 - c)^2` of
    the area fraction `c = pi n d^2 / 4`, with `n` the density moment and `d` the diameter of the disks. The collision
    partners sit at one position, so the shift of one diameter of the full Enskog collision is left out. The system has
    the density `gas.x`.

    Args:
        positions:
            The number of positions.

        velocities:
            The number of points of each velocity axis.

        knudsen:
            The Knudsen number, the inverse of the collision frequency of the dilute gas.

        diameter:
            The diameter of the disks.

        half_width:
            The half-width of each velocity axis.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
            The solver of the problem: `'auto'` for the steps the system chooses, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bellomo et al. 2017
        - Enskog 1922
    """

    _topics = ('field', 'kinetic', 'phase space', 'collisions', 'pde')

    def __init__(
        self,
        *,
        positions: int = 8,
        velocities: int = 12,
        knudsen: float = 1.0,
        diameter: float = 0.2,
        half_width: float = 6.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = KINETIC_SOLVER,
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
        self.positions = positions
        self.velocities = velocities
        self.knudsen = knudsen
        self.diameter = diameter
        self.half_width = half_width

    def _build_system(self) -> System:
        """Return the system of a density wave of dense disks over one position and two velocity axes."""
        gas, frequency = BoltzmannEquationSystem._get_uniform_gas(
            self.positions,
            self.velocities,
            self.knudsen,
            self.half_width,
        )
        area = math.pi * self.diameter**2 / 4

        def contact(s: SimpleNamespace) -> Expression:
            fraction = area * moment(s.candidate.x, 0, axes=VELOCITY_AXES)
            return frequency * (1 - 7 * fraction / 16) / (1 - fraction) ** 2

        stream = AdvectionInteraction(
            'stream',
            target='gas',
            state='x',
            drift=BoltzmannEquationSystem._get_plane_streaming,
        )
        collide = EncounterInteraction(
            'collide',
            candidate='gas',
            cross_section=BoltzmannEquationSystem._get_maxwell_molecules,
            factor=contact,
        )
        return System(
            self.label,
            elements=[gas],
            interactions=[stream, collide],
        )


SYSTEM = 'enskog'
POSITIONS, VELOCITIES = 16, 16
SPACING = 12.0 / VELOCITIES
KNUDSEN = 0.2


def density_wave(_, values):
    """Return the component of wave number 1 of the density over position."""
    density = np.reshape(values['gas.x'], (POSITIONS, -1)).sum(axis=1) * SPACING**2
    return 2 * density @ np.sin(2 * np.pi * np.arange(POSITIONS) / POSITIONS) / POSITIONS


observables = [Observable('density_wave', function=density_wave)]
system = EnskogSystem(positions=POSITIONS, velocities=VELOCITIES, knudsen=KNUDSEN, diameter=0.8)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
solver = StrangSplittingSolver(SemiLagrangianSolver(0.1), RungeKuttaSolver(dt=0.05), 0.1)
trajectory = (
    system.set_params(solver=solver, observables=observables)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(56) * 0.1)
)

# %%
# Crowding acts as a smaller Knudsen number
# -----------------------------------------
# At a mean density of 1 the area fraction of disks of diameter `d` is `pi d^2 / 4`. A larger diameter should bring the
# gas closer to a fluid, in which the density wave returns strongly after it vanishes. If the contact value at the mean
# density is what matters, each curve should fall on the markers of the Boltzmann equation at the Knudsen number divided
# by that contact value.


def relative_wave(gas):
    """Return the times and the density wave of a gas, relative to its start."""
    run = gas.set_params(solver=solver, observables=observables).prepare().simulate(horizon=np.arange(56) * 0.1)
    wave = run.get_values('density_wave')
    return run.times, wave / wave[0]


fig, axis = plt.subplots(figsize=(7, 4))
for diameter in (0.01, 0.5, 0.8):
    fraction = np.pi * diameter**2 / 4
    contact = (1 - 7 * fraction / 16) / (1 - fraction) ** 2
    dense = EnskogSystem(positions=POSITIONS, velocities=VELOCITIES, knudsen=KNUDSEN, diameter=diameter)
    times, wave = relative_wave(dense)
    line = axis.plot(times, wave, label=f'Enskog, diameter {diameter:g}, contact value {contact:.2f}')[0]
    dilute = BoltzmannEquationSystem(positions=POSITIONS, velocities=VELOCITIES, knudsen=KNUDSEN / contact)
    times, wave = relative_wave(dilute)
    axis.plot(times[::4], wave[::4], 'o', markersize=4, color=line.get_color())
axis.plot([], [], 'o', markersize=4, color='gray', label='Boltzmann, Knudsen number over the contact value')
axis.set_xlabel('time t')
axis.set_ylabel('density wave relative to its start')
axis.set_title('Crowding speeds up collisions')
axis.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the contact value relaxes the gas faster than the
# Boltzmann equation at a higher density. The checks of `EncounterInteraction` of `shared.general.kinetics`
# follow.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(EnskogSystem(positions=POSITIONS, velocities=VELOCITIES, knudsen=KNUDSEN, diameter=0.8))
dilute = EnskogSystem(diameter=1e-6).prepare().simulate(horizon=0.2)
packed = EnskogSystem(diameter=0.5).prepare().simulate(horizon=0.2)
start = np.asarray(dilute.get_values('gas.x'))[0]
assert (
    np.abs(np.asarray(packed.get_values('gas.x'))[-1] - start).max()
    >= np.abs(np.asarray(dilute.get_values('gas.x'))[-1] - start).max()
)

CLASSES = 3
SIZE, HALF_WIDTH = 32, 8.0


class MeetingInteraction(EncounterInteraction):
    """Encounter that binds its candidates as `walkers` and its field as `medium`."""

    def __init__(
        self,
        label: str,
        *,
        walkers: Role,
        medium: Role,
        rate: Callable[[SimpleNamespace], object] | None = None,
        kernel: Callable[[SimpleNamespace], object] | None = None,
    ) -> None:
        super().__init__(label, candidate=walkers, field=medium, rate=rate, kernel=kernel)
        self.walkers = walkers
        self.medium = medium

    def _get_role(self, role: str) -> str:
        """Return `walkers` for the candidate and `medium` for the field."""
        return {'candidate': 'walkers', 'field': 'medium'}.get(role, role)


def _densities(encounter, until, initial=(0.2, 0.3, 0.5)):
    """Return the candidate densities over time, meeting a constant field of density 1."""
    system = System(
        elements=[
            NonnegativeElement('candidates', x=list(initial), space=LatticeSpace(CLASSES, boundary='fixed')),
            NonnegativeElement('field', x=[1.0], n_members=1),
        ],
        interactions=[encounter],
        space=LatticeSpace(CLASSES, boundary='fixed'),
    )
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, until + 0.5 / 2, 0.5))
    return np.asarray(trajectory.times), trajectory.get_values('candidates.x')


def test_conservative_encounters_move_the_density_and_keep_its_total() -> None:
    """Test that encounters whose kernel moves every candidate to the first class keep the total and empty the rest."""
    kernel = np.zeros((CLASSES, 1, CLASSES))
    kernel[:, :, 0] = 1.0
    encounter = EncounterInteraction(
        'gather',
        candidate='candidates',
        field='field',
        rate=lambda s: 1.0,
        kernel=lambda s: kernel,
    )
    times, densities = _densities(encounter, 4.0)
    np.testing.assert_allclose(densities.sum(axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(densities[:, 1:].sum(axis=1), 0.8 * np.exp(-times), rtol=1e-3)


def test_destructive_encounters_remove_the_candidates() -> None:
    """Test that destructive encounters remove the candidates as `exp(-t / 2)`.

    The encounters occur at rate 0.5 with a field of density 1.
    """
    encounter = EncounterInteraction(
        'removal',
        candidate='candidates',
        field='field',
        rate=lambda s: 0.5,
        outcome='destructive',
    )
    times, densities = _densities(encounter, 4.0)
    np.testing.assert_allclose(densities.sum(axis=1), np.exp(-0.5 * times), rtol=1e-3)


def test_proliferative_encounters_create_candidates_of_their_own_class() -> None:
    """Test that proliferative encounters without a kernel grow every class as `exp(0.5 t)`."""
    encounter = EncounterInteraction(
        'growth',
        candidate='candidates',
        field='field',
        rate=lambda s: 0.5,
        outcome='proliferative',
    )
    times, densities = _densities(encounter, 2.0)
    np.testing.assert_allclose(densities, np.outer(np.exp(0.5 * times), [0.2, 0.3, 0.5]), rtol=1e-3)


def test_check_rejects_outcomes_and_functions_it_cannot_take() -> None:
    """Test that outcomes and functions the encounter cannot take raise errors.

    An unknown outcome, a rate that is not callable, or a conservative move without kernel raise errors.
    """
    for arguments, match in [
        ({'rate': lambda s: 1.0, 'outcome': 'merge'}, 'outcome of encounter'),
        ({'rate': 1.0, 'outcome': 'destructive'}, 'functions of the namespace'),
        ({'rate': lambda s: 1.0}, 'Give `kernel`'),
    ]:
        with expect_error(ValidationError, match):
            EncounterInteraction('encounter', candidate='candidates', field='field', **arguments).prepare()


def test_get_laws_reads_renamed_candidate_and_field() -> None:
    """Test that an encounter that binds `walkers` and `medium` gives the densities of the plain encounter."""
    kernel = np.zeros((CLASSES, 1, CLASSES))
    kernel[:, :, 0] = 1.0
    arguments = {'rate': lambda s: 1.0, 'kernel': lambda s: kernel}
    _, plain = _densities(EncounterInteraction('gather', candidate='candidates', field='field', **arguments), 2.0)
    _, renamed = _densities(MeetingInteraction('gather', walkers='candidates', medium='field', **arguments), 2.0)
    np.testing.assert_allclose(renamed, plain)


def test_linear_encounter_erases_polarization_at_the_rate_of_the_noise() -> None:
    """Keep the density and decay the polarization at the rate given by the first Fourier coefficient of the noise."""
    axis = ('theta', 32, 0.0, 2 * np.pi, True)
    space = PhaseSpace(LatticeSpace((3,)), [axis]).prepare()
    theta = space.coordinates_['theta']
    start = np.tile(np.exp(2.78 * np.cos(theta)), (3, 1))
    assert np.allclose((start[0] * np.cos(theta)).sum() / start[0].sum(), 0.8, rtol=0, atol=0.01)
    gaps = theta[:, None] - theta[None, :]
    spread = 0.5
    noise = np.exp(-(np.minimum(np.abs(gaps), 2 * np.pi - np.abs(gaps)) ** 2) / (2 * spread**2))
    noise /= noise.sum(axis=0, keepdims=True)
    gas = NonnegativeElement('gas', x=start, space=space)
    diffusion = EncounterInteraction('noise', candidate='gas', rate=lambda _: 2.0, kernel=lambda _: noise.T)
    trajectory = (
        System(elements=[gas], interactions=[diffusion], solver=RungeKuttaSolver(dt=0.01))
        .prepare()
        .simulate(horizon=_horizon(1, 0.01))
    )
    values = np.asarray(trajectory.get_values('gas.x')).reshape(-1, 3, 32)
    assert np.abs(values[-1].sum(axis=1) / start.sum(axis=1) - 1.0).max() < 1e-12
    polarization = (values[-1] * np.cos(theta)).sum(axis=1) / (start * np.cos(theta)).sum(axis=1)
    coefficient = np.sum(noise.T[0] * np.cos(theta - theta[0]))
    assert np.allclose(polarization, np.exp(-2.0 * (1.0 - coefficient)), rtol=0, atol=1e-6)


def test_encounter_pairs_classes_at_the_same_position() -> None:
    """Run a bilinear encounter at every position, the positions apart from one another."""
    space = PhaseSpace(LatticeSpace((2,)), [('c', 2, 0.0, 1.0, False)]).prepare()
    start = np.array([[1.0, 0.0], [0.0, 1.0]])
    gas = NonnegativeElement('gas', x=start, space=space)
    kernel = np.zeros((2, 2, 2))
    kernel[:, :, 1] = 1.0
    move = EncounterInteraction('move', candidate='gas', field='gas', rate=lambda _: 1.0, kernel=lambda _: kernel)
    trajectory = (
        System(elements=[gas], interactions=[move], solver=RungeKuttaSolver(dt=0.01))
        .prepare()
        .simulate(horizon=_horizon(1, 0.01))
    )
    final = trajectory.get_values('gas.x')[-1].reshape(2, 2)
    assert np.allclose(final.sum(axis=1), [1.0, 1.0], rtol=1e-6, atol=1e-12)
    assert np.allclose(final[1], [0.0, 1.0], rtol=1e-6, atol=1e-12)
    assert np.allclose(final[0, 0], np.exp(-1.0), rtol=1e-6, atol=0)


def test_encounter_rate_reads_the_coordinate_of_the_candidate_class() -> None:
    """Remove a density at a rate that reads the coordinate of its class."""
    space = PhaseSpace(LatticeSpace((1,)), [('c', 2, 0.0, 4.0, False)]).prepare()
    gas = NonnegativeElement('gas', x=1.0, space=space)
    level = NonnegativeElement('level', x=1.0, space=space)
    remove = EncounterInteraction(
        'remove',
        candidate='gas',
        field='level',
        rate=lambda _: coordinate('c'),
        outcome='destructive',
    )
    system = System(elements=[gas, level], interactions=[remove], solver=RungeKuttaSolver(dt=0.01))
    final = system.prepare().simulate(horizon=0.1)
    expected = np.exp(-0.1 * 2.0 * np.array([1.0, 3.0]))
    assert np.allclose(final.get_values('gas.x')[-1], expected, rtol=1e-6, atol=0)


def test_encounter_without_field_needs_conservative_outcome() -> None:
    """Raise a named error for a destructive encounter without a field."""
    interaction = EncounterInteraction('e', candidate='gas', rate=lambda _: 1.0, outcome='destructive')
    with expect_error(ValidationError, 'Give `field`'):
        interaction.prepare()


def maxwell(_speed: object, _cosine: object) -> float:
    """Return the cross-section of Maxwell molecules in two velocity dimensions."""
    return 1 / (2 * np.pi)


def bkw(time: float, vx: npt.NDArray[np.float64], vy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the Bobylev-Krook-Wu solution of Maxwell molecules in two velocity dimensions."""
    scale = 1 - np.exp(-time / 8) / 2
    squared = vx**2 + vy**2
    return (
        np.exp(-squared / (2 * scale)) / (2 * np.pi * scale**2) * (2 * scale - 1 + (1 - scale) / (2 * scale) * squared)
    )


def velocity_space() -> tuple[PhaseSpace, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return a phase space of one position and two velocity axes, with the velocity grids."""
    axes = [('vx', SIZE, -HALF_WIDTH, HALF_WIDTH, False), ('vy', SIZE, -HALF_WIDTH, HALF_WIDTH, False)]
    space = PhaseSpace(LatticeSpace((1,)), axes).prepare()
    vx, vy = np.meshgrid(space.coordinates_['vx'], space.coordinates_['vy'], indexing='ij')
    return space, vx, vy


def test_check_rejects_values_it_cannot_take() -> None:
    """Raise named errors for a state that is no name and functions that are not callable."""
    with expect_error(ValidationError, 'no name'):
        EncounterInteraction('c', candidate='gas', state='1f', cross_section=maxwell).prepare()
    with expect_error(ValidationError, 'cross-section'):
        EncounterInteraction('c', candidate='gas', cross_section=1.0).prepare()
    with expect_error(ValidationError, 'factor'):
        EncounterInteraction('c', candidate='gas', cross_section=maxwell, factor=2.0).prepare()


def test_check_rejects_a_cross_section_with_other_settings() -> None:
    """Raise named errors for a cross-section with a rate and a factor without a cross-section."""
    with expect_error(ValidationError, 'sets the rate'):
        EncounterInteraction('c', candidate='gas', rate=lambda _: 1.0, cross_section=maxwell).prepare()
    with expect_error(ValidationError, 'scales a cross-section'):
        EncounterInteraction(
            'c',
            candidate='gas',
            rate=lambda _: 1.0,
            kernel=lambda _: 1.0,
            factor=lambda _: 2.0,
        ).prepare()


def test_bkw_solution_within_1e_4_and_density_constant() -> None:
    """Match the exact BKW solution within 1e-4 at time 5, and keep the density within 1e-12."""
    space, vx, vy = velocity_space()
    start = bkw(0.0, vx, vy)
    gas = NonnegativeElement('gas', x=start[None], space=space)
    collide = EncounterInteraction('c', candidate='gas', cross_section=maxwell)
    trajectory = (
        System(elements=[gas], interactions=[collide], solver=RungeKuttaSolver(dt=0.1))
        .prepare()
        .simulate(horizon=_horizon(5, 0.1))
    )
    final = trajectory.get_values('gas.x')[-1].reshape(SIZE, SIZE)
    assert np.abs(final - bkw(5.0, vx, vy)).max() < 1e-4
    assert abs(final.sum() / start.sum() - 1.0) < 1e-12


def test_density_factor_speeds_relaxation_twice() -> None:
    """Reach every intermediate state in half the time, within 1 percent, with a density factor of 2."""
    space, vx, vy = velocity_space()
    start = bkw(0.0, vx, vy)
    gas = NonnegativeElement('gas', x=start[None], space=space)
    plain = EncounterInteraction('c', candidate='gas', cross_section=maxwell)
    faster = EncounterInteraction('c', candidate='gas', cross_section=maxwell, factor=lambda _: 2.0)
    slow = (
        System(elements=[gas], interactions=[plain], solver=RungeKuttaSolver(dt=0.1))
        .prepare()
        .simulate(horizon=_horizon(2, 0.1))
    )
    first = slow.get_values('gas.x')[-1]
    fast = (
        System(elements=[gas], interactions=[faster], solver=RungeKuttaSolver(dt=0.05))
        .prepare()
        .simulate(horizon=_horizon(1, 0.05))
    )
    second = fast.get_values('gas.x')[-1]
    assert np.abs(first - second).max() / np.abs(first - start.ravel()).max() < 0.01


def test_collision_without_velocity_axes_is_a_law_space_issue() -> None:
    """Report a collision on a lattice without class axes, with the fix of an interval axis."""
    gas = NonnegativeElement('gas', x=1.0, space=LatticeSpace((4,)))
    collide = EncounterInteraction('c', candidate='gas', cross_section=maxwell)
    report = PassCompiler().prepare(System(elements=[gas], interactions=[collide])).report_
    issues = [issue for issue in report.issues if issue.code == 'law-space']
    assert issues
    assert '(name, size, low, high, False)' in issues[0].fix


def test_collision_on_periodic_axis_is_a_law_space_issue() -> None:
    """Report a collision on a phase space whose class axes are not two intervals."""
    axes = [('vx', 8, -1.0, 1.0, False), ('vy', 8, 0.0, 6.0, True)]
    gas = NonnegativeElement('gas', x=1.0, space=PhaseSpace(LatticeSpace((1,)), axes))
    collide = EncounterInteraction('c', candidate='gas', cross_section=maxwell)
    report = PassCompiler().prepare(System(elements=[gas], interactions=[collide])).report_
    assert any(issue.code == 'law-space' for issue in report.issues)


test_conservative_encounters_move_the_density_and_keep_its_total()
test_destructive_encounters_remove_the_candidates()
test_proliferative_encounters_create_candidates_of_their_own_class()
test_check_rejects_outcomes_and_functions_it_cannot_take()
test_get_laws_reads_renamed_candidate_and_field()
test_linear_encounter_erases_polarization_at_the_rate_of_the_noise()
test_encounter_pairs_classes_at_the_same_position()
test_encounter_rate_reads_the_coordinate_of_the_candidate_class()
test_encounter_without_field_needs_conservative_outcome()
test_check_rejects_values_it_cannot_take()
test_check_rejects_a_cross_section_with_other_settings()
test_bkw_solution_within_1e_4_and_density_constant()
test_density_factor_speeds_relaxation_twice()
test_collision_without_velocity_axes_is_a_law_space_issue()
test_collision_on_periodic_axis_is_a_law_space_issue()
