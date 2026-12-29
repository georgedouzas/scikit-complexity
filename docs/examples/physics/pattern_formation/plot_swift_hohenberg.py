"""
# Swift-Hohenberg

Slightly above the onset of convection, small random noise organizes itself into parallel rolls of one preferred width,
the wavelength `2π`. Patches of rolls with different orientations meet at defects and slowly straighten out.
"""

# %%
# The field starts from noise of amplitude 0.01 on a periodic square of side `16π`, eight roll wavelengths, at the
# distance `r = 0.3` above onset. The catalog defaults integrate it with an exponential time differencing solver, and
# the default blueprint shows the field as an image.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, var

from shared.checks import check_system, expect_error
from shared.general.gradients import GradientInteraction
from shared.physics.ordering import PhaseFieldElement
from skcomplex.analysis import domains, spectrum
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import gradient, laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver, SplitSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

SWIFT_HOHENBERG_SOLVER = SplitSolver(method='etdrk4', dt=0.5)


class PatternFieldElement(Element):
    """Sites of a real field `u` whose patterns a free energy selects.

    Args:
        label:
            The label of the field.

        u:
            The initial value of the field, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class SwiftHohenbergEnergyInteraction(GradientInteraction):
    """Gradient flow of a field in the Swift-Hohenberg free energy.

    The flow is `u_t = r u - (1 + laplacian)^2 u + g u^2 - u^3`.

    The free energy is `F = integral -r u^2 / 2 + ((1 + laplacian) u)^2 / 2 - g u^3 / 3 + u^4 / 4`. Above onset,
    `r > 0`, the modes of wavenumber near 1 grow into rolls, or into hexagons for a large enough quadratic term `g`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field.

        state:
            The name of the state of the field.

        r:
            The distance above onset.

        g:
            The strength of the quadratic term, which breaks the symmetry `u -> -u`.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'u',
        r: float = 0.3,
        g: float = 0.0,
    ) -> None:
        super().__init__(label, target=target, coordinates=state, variational=True)
        self.state = state
        self.r = r
        self.g = g

    def _get_potential(self, namespace: SimpleNamespace) -> Expression:
        """Return the Swift-Hohenberg free energy density.

        The density is `-r u^2 / 2 + (u + laplacian(u))^2 / 2 - g u^3 / 3 + u^4 / 4`.

        Args:
            namespace:
                The namespace of the symbols the density can use.

        Returns:
            density:
                The density of the free energy.
        """
        u, r, g = namespace.get_value(f'{self.target}.{self.state}'), namespace.get_value('r'), namespace.get_value('g')
        return -r * u**2 / 2 + (u + laplacian(u)) ** 2 / 2 - g * u**3 / 3 + u**4 / 4


class SwiftHohenbergSystem(BaseSystem):
    """The Swift-Hohenberg equation `u_t = r u - (1 + laplacian)^2 u - u^3`.

    The equation forms rolls of length 2 pi.

    Above onset, `r > 0`, small noise grows into rolls whose wavenumber is near 1, the fastest growing one. The system
    has the field `cells.u`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        length:
            The side of the domain.

        r:
            The distance above onset.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the noise.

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
            The solver of the problem: `'auto'` for exponential steps of 0.5, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Swift and Hohenberg 1977
        - Cross and Hohenberg 1993
        - Datseris and Parlitz 2022
    """

    _topics = ('field', 'rolls', 'convection', 'spectral', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        length: float = 16 * math.pi,
        r: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SWIFT_HOHENBERG_SOLVER,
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
        self.length = length
        self.r = r

    def _build_system(self) -> System:
        """Return the system of the Swift-Hohenberg equation from small noise."""
        shape = tuple(self.shape)
        u = 0.01 * check_random_state(self.random_state).uniform(-1.0, 1.0, size=shape)
        space = LatticeSpace(shape, spacing=self.length / shape[0], discretization='spectral')
        return System(
            self.label,
            components=[
                PatternFieldElement('cells', u=u.ravel(), space=space),
                SwiftHohenbergEnergyInteraction('energy', target='cells', r=self.r),
            ],
        )


SYSTEM = 'swift_hohenberg'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = SwiftHohenbergSystem(random_state=0).prepare().simulate(horizon=np.arange(41) * 5, observers=[observer])

# %%
# Selected wavelength
# -------------------
# The linear growth rate `r - (1 - k^2)^2` is largest at the wavenumber `k = 1`. The structure factor of the final
# field should peak there, and the dominant wavelength measured from the pattern should be close to `2π`.

field = trajectory.get_lattice('cells.u')[-1]
spacing = 16 * np.pi / field.shape[0]
factor = spectrum(field, kind='structure-factor', kind_params={'spacing': spacing})
wavelength = domains(field, kind='wavelength', kind_params={'spacing': spacing}).wavelength[0]
fig, (image, spectrum_axes) = plt.subplots(1, 2, figsize=(10, 4))
image.imshow(field, cmap='viridis', extent=(0, 16 * np.pi, 0, 16 * np.pi))
image.set_xlabel('x')
image.set_ylabel('y')
image.set_title(f'Rolls of wavelength {wavelength:.2f} (2π = {2 * np.pi:.2f})')
spectrum_axes.plot(factor.wavenumbers, factor.power, 'o-', markersize=3)
spectrum_axes.axvline(1.0, linestyle='--', color='black', label='k = 1')
spectrum_axes.set_xlabel('wavenumber k')
spectrum_axes.set_ylabel('structure factor S(k)')
spectrum_axes.set_title('The structure factor peaks at k = 1')
spectrum_axes.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the critical mode grows to the roll amplitude `sqrt(4 r / 3)`
# above onset and decays below it, and the general gradient interaction gives gradient flows, Newtonian motion, and the
# Allen-Cahn and Cahn-Hilliard equations of a free energy density.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(SwiftHohenbergSystem(random_state=0))


def _amplitude(r):
    """Return the amplitude of a small mode of wavenumber 1 after a run of the Swift-Hohenberg equation."""
    sites = 64
    phi = 0.01 * np.cos(np.arange(sites) * 2 * np.pi / sites * 8)
    space = LatticeSpace((sites,), spacing=16 * np.pi / sites, discretization='spectral')
    field = PhaseFieldElement('cells', phi=phi, space=space)
    energy = SwiftHohenbergEnergyInteraction('energy', target='cells', state='phi', r=r)
    system = System(components=[field, energy], solver=SplitSolver(method='etdrk4', dt=0.1))
    trajectory = system.prepare().simulate(horizon=np.arange(61.0))
    return np.abs(trajectory.get_values('cells.phi')[-1]).max()


assert abs(_amplitude(0.3) - np.sqrt(4 * 0.3 / 3)) < 0.02
assert _amplitude(-0.3) < 1e-4

# The checks of `GradientInteraction` of `shared.general.gradients`, which the Swift-Hohenberg energy is.

KAPPA = 0.5


class OrderRateInteraction(Interaction):
    """Rate of an order parameter `phi` written by hand as a function of it."""

    def __init__(self, label: str, *, target: Role, rate: Callable[[Expression], Expression]) -> None:
        super().__init__(label)
        self.target = target
        self.rate = rate

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the order parameter."""
        super()._prepare(context)
        phi = context.get_value(f'{self.target}.phi')
        self.laws_ = [DynamicLaw(target=phi.diff(context.get_value('time')), rate=self.rate(phi))]


def _allen_cahn(phi):
    """Return the Allen-Cahn rate."""
    return phi - phi**3 + KAPPA * laplacian(phi)


def _cahn_hilliard(phi):
    """Return the Cahn-Hilliard rate."""
    return laplacian(phi**3) - laplacian(phi) - KAPPA * laplacian(laplacian(phi))


class PairWellInteraction(GradientInteraction):
    """Harmonic well between two members, which moves both."""

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        k: float = 1.0,
    ) -> None:
        super().__init__(label, target=first, inertia=True)
        self.first = first
        self.second = second
        self.k = k

    def _get_potential(self, s):
        """Return `k |x_first - x_second|**2 / 2`."""
        gap = s.get_value(f'{self.first}.x') - s.get_value(f'{self.second}.x')
        return s.get_value('k') * gap.dot_product(gap) / 2


def _harmonic(label, k, *, inertia=False):
    """Return a harmonic gradient on the state `x` of a target, a gradient flow or with inertia Newton's law."""
    return GradientInteraction(
        f'{label}_well',
        target=label,
        potential=lambda s: k * s.get_value(f'{label}.x').dot_product(s.get_value(f'{label}.x')) / 2,
        inertia=inertia,
    )


def _density(label):
    """Return the Ginzburg-Landau density with a gradient term of the order parameter `phi` of an element."""

    def density(s):
        phi = s.get_value(f'{label}.phi')
        gradients = gradient(phi)
        return phi**4 / 4 - phi**2 / 2 + KAPPA * gradients.dot_product(gradients) / 2

    return density


def _field(until, interaction):
    """Return the order parameter of a periodic field with a fixed random start after a time."""
    rng = np.random.default_rng(0)
    space = LatticeSpace((16, 16), spacing=1.0, boundary='periodic')
    field = Element('mixture', states={'phi': 0.1 * rng.uniform(-1.0, 1.0, (16, 16))}, space=space)
    system = System(components=[field, interaction]).prepare()
    return system.simulate(horizon=np.arange(0.0, until + 0.05 / 2, 0.05)).get_values('mixture.phi')


def _run_gradient(system, until, dt):
    """Return the trajectory of a system solved to a tight tolerance."""
    system.set_params(solver=ScipyODESolver(rtol=1e-10, atol=1e-12))
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def test_simulate_gives_the_gradient_flow_and_the_newtonian_motion() -> None:
    """Test that a harmonic gradient decays a flowing state and oscillates a state under Newton's law."""
    system = System(
        components=[
            Element('slow', states={'x': [1.0]}),
            Element('fast', states={'x': [1.0]}, constants={'m': 2.0}),
            _harmonic('slow', 2.0),
            _harmonic('fast', 4.0, inertia=True),
        ],
    )
    trajectory = _run_gradient(system, 2 * np.pi, 0.1)
    times = trajectory.times
    np.testing.assert_allclose(trajectory.get_values('slow.x')[:, 0], np.exp(-2.0 * times), atol=1e-8)
    np.testing.assert_allclose(trajectory.get_values('fast.x')[:, 0], np.cos(np.sqrt(2.0) * times), atol=1e-7)


def test_simulate_moves_every_role_of_a_subclass() -> None:
    """Test that a gradient of two members keeps their centre of mass and oscillates their gap."""
    system = System(
        components=[
            Element('a', states={'x': [-1.0]}, constants={'m': 1.0}),
            Element('b', states={'x': [1.0]}, constants={'m': 1.0}),
            PairWellInteraction('well', first='a', second='b', k=0.5),
        ],
    )
    trajectory = _run_gradient(system, np.pi, 0.1)
    a, b = trajectory.get_values('a.x')[:, 0], trajectory.get_values('b.x')[:, 0]
    np.testing.assert_allclose(a + b, 0.0, atol=1e-9)
    np.testing.assert_allclose(b - a, 2.0 * np.cos(trajectory.times), atol=1e-6)


def test_prepare_gives_the_functional_derivative_of_a_density() -> None:
    """Test that the Laplacian and the gradient forms of a density give one functional derivative."""
    phi = var('phi')
    target = SimpleNamespace(phi=phi)
    by_gradient = GradientInteraction('a', target='f', coordinates='phi', potential=_density('f'), variational=True)
    by_laplacian = GradientInteraction(
        'b',
        target='f',
        coordinates='phi',
        potential=lambda s: s.get_value('f.phi') ** 4 / 4
        - s.get_value('f.phi') ** 2 / 2
        - KAPPA * s.get_value('f.phi') * laplacian(s.get_value('f.phi')) / 2,
        variational=True,
    )
    rates = [item._prepare_in(SimpleNamespace(target=target)).laws_[0].rate for item in (by_gradient, by_laplacian)]
    expected = phi - phi**3 + KAPPA * laplacian(phi)
    assert all(bool((rate - expected).expand() == 0) for rate in rates)


def test_simulate_matches_the_allen_cahn_equation() -> None:
    """Test that the variational gradient of the Ginzburg-Landau density gives the Allen-Cahn trajectory."""
    allen_cahn = GradientInteraction(
        'ordering',
        target='mixture',
        coordinates='phi',
        potential=_density('mixture'),
        variational=True,
    )
    by_hand = OrderRateInteraction('ordering', target='mixture', rate=_allen_cahn)
    np.testing.assert_allclose(_field(2.0, allen_cahn), _field(2.0, by_hand), atol=1e-10)


def test_simulate_matches_the_cahn_hilliard_equation_and_conserves_the_total() -> None:
    """Test that the conserved variational gradient gives the Cahn-Hilliard trajectory and keeps the total."""
    cahn_hilliard = GradientInteraction(
        'ordering',
        target='mixture',
        coordinates='phi',
        potential=_density('mixture'),
        variational=True,
        conserved=True,
    )
    values = _field(1.0, cahn_hilliard)
    by_hand = OrderRateInteraction('ordering', target='mixture', rate=_cahn_hilliard)
    np.testing.assert_allclose(values, _field(1.0, by_hand), atol=1e-8)
    np.testing.assert_allclose(values.sum(axis=1), values[0].sum(), atol=1e-9)


def test_prepare_rejects_invalid_arguments() -> None:
    """Test that `prepare` rejects a state that is not a name, or a potential that is not callable."""
    for arguments, message in [
        ({'coordinates': ('x', '2y')}, 'Give names of states'),
        ({'potential': 'quadratic'}, 'function of the namespace'),
    ]:
        with expect_error(ValidationError, message):
            GradientInteraction('gradient', target='walkers', **arguments).prepare()


def test_simulate_divides_every_member_by_its_own_mass() -> None:
    """Test that a well between two members of masses 1 and 3 keeps the momentum `x_a' + 3 x_b'` at 0."""
    system = System(
        components=[
            Element('a', states={'x': [-1.0]}, constants={'m': 1.0}),
            Element('b', states={'x': [1.0]}, constants={'m': 3.0}),
            PairWellInteraction('well', first='a', second='b'),
        ],
    )
    trajectory = system.prepare().simulate(horizon=_horizon(2, 0.1))
    momentum = trajectory.get_values("a.x'")[:, 0] + 3.0 * trajectory.get_values("b.x'")[:, 0]
    np.testing.assert_allclose(momentum, 0.0, atol=1e-9)


def test_simulate_divides_by_the_mass_of_newton_law() -> None:
    """Test that a harmonic well over the mass `4` oscillates at the frequency `1 / 2`."""
    well = _harmonic('body', 1.0, inertia=True)
    system = System(components=[Element('body', states={'x': [1.0]}, constants={'m': 4.0}), well])
    trajectory = _run_gradient(system, np.pi, np.pi)
    assert np.allclose(float(trajectory.get_values('body.x')[-1][0]), 0.0, rtol=0, atol=1e-6)


def test_inertia_without_a_mass_moves_the_second_derivative_by_the_force() -> None:
    """Test that a harmonic well with inertia on an element with no mass reverses it after half a period `pi`."""
    well = _harmonic('body', 1.0, inertia=True)
    system = System(components=[Element('body', states={'x': [1.0]}), well])
    trajectory = _run_gradient(system, np.pi, np.pi)
    assert np.allclose(float(trajectory.get_values('body.x')[-1][0]), -1.0, rtol=0, atol=1e-6)


test_simulate_gives_the_gradient_flow_and_the_newtonian_motion()
test_simulate_moves_every_role_of_a_subclass()
test_prepare_gives_the_functional_derivative_of_a_density()
test_simulate_matches_the_allen_cahn_equation()
test_simulate_matches_the_cahn_hilliard_equation_and_conserves_the_total()
test_prepare_rejects_invalid_arguments()
test_simulate_divides_every_member_by_its_own_mass()
test_simulate_divides_by_the_mass_of_newton_law()
test_inertia_without_a_mass_moves_the_second_derivative_by_the_force()
