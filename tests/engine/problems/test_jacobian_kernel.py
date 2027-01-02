"""Test the `_jacobian_kernel` module of `skcomplex.engine.problems`."""

import importlib

import numpy as np
import pytest
from sage.all__sagemath_symbolics import sin, tanh

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    convolve,
    displacement,
    divergence,
    inverse_helmholtz,
    laplacian,
    neighbors,
    partial,
    reduction,
    where,
)
from skcomplex.components.spaces import CellComplexSpace, ContinuousSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import NumpyBackend
from skcomplex.engine.compile._field_lowering import FieldLowering
from skcomplex.engine.problems import RunState
from skcomplex.engine.solvers import ScipyODESolver, SplitSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System

from ...conftest import _gray_scott, _horizon

RNG = np.random.default_rng(1)
PAYOFF = RNG.normal(size=(20, 20))
KURAMOTO_SIVASHINSKY_SOLVER = SplitSolver(method='etdrk4', dt=0.25)


def _system(label, laws, states, size=None, space=None, *, constants=None, **settings):
    """Return one element of states and constants, of a size or on a space, whose interaction `laws` sets its laws."""
    element = Element(label, states=states, constants={**(constants or {}), 'n_members': size}, space=space)
    return System(
        components=[element, Interaction('laws', laws=laws)],
        **settings,
    )


def _problem(system):
    """Return the problem a system compiles to."""
    return system.prepare().system_._problem


def _finite_differences(problem, x, p, step=1e-6):
    """Return the central finite-difference Jacobian of a drift."""
    columns = []
    for index in range(x.size):
        shift = np.zeros(x.size)
        shift[index] = step
        columns.append((problem.drift(0.0, x + shift, p) - problem.drift(0.0, x - shift, p)) / (2 * step))
    return np.stack(columns, axis=1)


@pytest.mark.parametrize(
    'laws',
    [
        pytest.param(
            lambda x, y: [DynamicLaw(target=x, rate=-x + tanh(reduction(x)) + reduction(x**2, kind='mean'))],
            marks=pytest.mark.slow,
        ),
        lambda x, y: [
            DynamicLaw(target=x, rate=x * (reduction(x, weights=PAYOFF) - reduction(x * reduction(x, weights=PAYOFF)))),
            DynamicLaw(
                target=y,
                rate=reduction(x * y, kind='max')
                + reduction(y, kind='var')
                - reduction(sin(x), kind='min')
                + reduction(y, kind='mean', where=x > 0) * reduction(y > 0, kind='count'),
            ),
        ],
        lambda x, y: [DynamicLaw(target=x, rate=where(x > 0, reduction(y**2), -x)), DynamicLaw(target=y, rate=-y)],
    ],
    ids=['tanh of total', 'every kind', 'condition'],
)
def test_jacobian_against_finite_differences(laws):
    """Test that the exact Jacobian equals central finite differences and that its pattern covers every entry."""
    values = {'x': RNG.normal(size=20), 'y': RNG.normal(size=20)}
    problem = _problem(
        _system('group', lambda s: laws(s.get_value('group.x'), s.get_value('group.y')), values, size=20),
    )
    x, p = problem.initial_state, problem.initial_constants
    exact = problem.jacobian.prepare(problem).apply(RunState(0.0, x, p)).values_.toarray()
    estimate = _finite_differences(problem, x, p)
    np.testing.assert_allclose(exact, estimate, atol=1e-6)
    pattern = problem.jacobian.get_pattern().toarray()
    assert pattern[np.abs(estimate) > 1e-9].all()


def _pair_ring(size):
    """Return phase oscillators on a periodic ring, coupled by the sine of their phase differences within two sites."""
    values = {'theta': RNG.uniform(0, 2 * np.pi, size), 'x': np.arange(size, dtype=float)}
    ring = Element('ring', states=values, constants={'n_members': size})
    coupling = Interaction(
        'coupling',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('ring.theta'),
                rate=neighbors(
                    sin(s.get_value('ring.other').theta - s.get_value('ring.theta')),
                    neighborhood=Neighborhood('radius', {'radius': 2.5}),
                ),
            ),
        ],
    )
    space = ContinuousSpace(extent=(float(size),), boundary='periodic')
    return System(components=[ring, coupling], space=space)


@pytest.mark.slow
def test_jacobian_of_pair_sums_is_not_derived():
    """Test that the exact Jacobian of pairs within a radius raises an error that suggests finite differences."""
    problem = _problem(_pair_ring(10))
    with pytest.raises(ValidationError, match=r'reduce over neighbourhoods.*finite differences'):
        problem.jacobian.prepare(problem).apply(RunState(0.0, problem.initial_state, problem.initial_constants))


def test_pattern_is_omitted_above_the_limit():
    """Test that the pattern of a dense block above the size limit is omitted."""
    problem = _problem(
        _system(
            'group',
            lambda s: [DynamicLaw(target=s.get_value('group.x'), rate=reduction(s.get_value('group.x')))],
            {'x': 0.0},
            size=3000,
        ),
    )
    assert problem.jacobian.get_pattern() is None


def _reactive_heat(s):
    """Return heat with a cubic reaction, `du/dt = D laplacian(u) + r u (1 - u^2)`."""
    u = s.get_value('plate.u')
    return [DynamicLaw(target=u, rate=s.get_value('plate.D') * laplacian(u) + s.get_value('plate.r') * u * (1 - u**2))]


def _fisher_kpp(s):
    """Return the diffusion and the logistic growth of a density, `du/dt = D laplacian(u) + r u (1 - u)`."""
    u = s.get_value('line.u')
    return [DynamicLaw(target=u, rate=s.get_value('line.D') * laplacian(u) + s.get_value('line.r') * u * (1 - u))]


def _reactive_mesh(refine=2):
    """Return heat with a cubic reaction on the L-shaped mesh with fixed boundary temperatures."""
    grid = importlib.import_module('skfem').MeshTri.init_lshaped().refined(refine)
    space = CellComplexSpace(points=grid.p, cells=grid.t, boundary={'u': ('fixed', 0.5)})
    return _system('plate', _reactive_heat, {'u': 0.0}, space=space, constants={'D': 1.0, 'r': 1.0})


def _heat(s):
    """Return the diffusion of heat, `du/dt = D laplacian(u)`."""
    return [DynamicLaw(target=s.get_value('plate.u'), rate=s.get_value('plate.D') * laplacian(s.get_value('plate.u')))]


def _heat_square(shape):
    """Return heat diffusing from a hot square in the middle of a plate with zero-flux edges."""
    u = np.zeros(shape)
    u[tuple(slice(size // 2 - max(size // 8, 1), size // 2 + max(size // 8, 1)) for size in shape)] = 1.0
    space = LatticeSpace(shape, spacing=1.0, boundary={'u': 'zero-flux'})
    return _system('plate', _heat, {'u': u.ravel()}, space=space, constants={'D': 1.0})


def _heat_mesh(refine=2):
    """Return heat on the L-shaped mesh with fixed boundary temperatures."""
    grid = importlib.import_module('skfem').MeshTri.init_lshaped().refined(refine)
    space = CellComplexSpace(points=grid.p, cells=grid.t, boundary={'u': ('fixed', 0.5)})
    return _system('plate', _heat, {'u': 0.0}, space=space, constants={'D': 1.0})


def _kuramoto_sivashinsky(n_modes, length=32 * np.pi):
    """Return the Kuramoto-Sivashinsky front on a spectral line, from the start of Kassam and Trefethen."""
    spacing = length / n_modes
    positions = np.arange(1, n_modes + 1) * spacing
    u = np.cos(positions / 16) * (1 + np.sin(positions / 16))
    space = LatticeSpace(n_modes, spacing=spacing, discretization='spectral')
    transport = Interaction(
        'transport',
        laws=lambda s: [DynamicLaw(target=s.get_value('line.u'), rate=-divergence([s.get_value('line.u') ** 2 / 2]))],
    )
    linear = Interaction(
        'linear',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('line.u').diff(s.get_value('time')),
                rate=-laplacian(s.get_value('line.u')) - laplacian(laplacian(s.get_value('line.u'))),
            ),
        ],
    )
    return System(
        components=[Element('line', states={'u': u}, space=space), transport, linear],
        solver=KURAMOTO_SIVASHINSKY_SOLVER,
    )


def _fisher_line(size, boundary):
    """Return Fisher-KPP on a line with an edge condition."""
    space = LatticeSpace(size, spacing=0.25, boundary={'u': boundary})
    return _system('line', _fisher_kpp, {'u': 0.0}, space=space, constants={'D': 1.0, 'r': 1.0})


@pytest.mark.parametrize(('boundary', 'entries'), [('zero-flux', 2998), ('periodic', 3000)])
def test_stencil_pattern(boundary, entries):
    """Test that the three-point Laplacian gives a tridiagonal pattern, closed into a ring by periodic edges."""
    pattern = _problem(_fisher_line(1000, boundary)).jacobian.get_pattern()
    assert pattern.nnz == entries
    rows, columns = pattern.nonzero()
    assert set(np.abs(rows - columns)) <= ({0, 1, 999} if boundary == 'periodic' else {0, 1})


@pytest.mark.extra('finite-elements')
def test_mesh_pattern():
    """Test that the mesh pattern is the stiffness pattern with the diagonal on free nodes and empty fixed rows."""
    problem = _problem(_reactive_mesh())
    pattern = problem.jacobian.get_pattern().toarray()
    grid = importlib.import_module('skfem').MeshTri.init_lshaped().refined(2)
    stiffness = FieldLowering._get_mesh_laplacian(CellComplexSpace(points=grid.p, cells=grid.t)).toarray() != 0
    free = np.setdiff1d(np.arange(problem.initial_state.size), problem.constrained)
    assert problem.constrained.size
    assert not pattern[problem.constrained].any()
    expected = stiffness | np.eye(len(stiffness), dtype=bool)
    np.testing.assert_array_equal(pattern[free], expected[free])


@pytest.mark.parametrize(
    'build',
    [
        lambda: _heat_square((12, 12)),
        pytest.param(_heat_mesh, marks=pytest.mark.extra('finite-elements')),
    ],
    ids=['lattice', 'mesh'],
)
def test_pattern_agrees_with_split_solver(build):
    """Test that the pattern holds every entry of the sparse linear part of linear lattice and mesh fields."""
    problem = _problem(build())
    solver = SplitSolver().prepare(problem)
    solver._build_operator(problem.initial_constants)
    operator = solver.sparse_
    pattern = problem.jacobian.get_pattern().toarray()
    assert pattern[operator.toarray() != 0].all()


@pytest.mark.parametrize(
    ('system', 'block'),
    [
        (_pair_ring(12), 12),
        (_kuramoto_sivashinsky(16), 16),
    ],
    ids=['pairs', 'spectral'],
)
def test_run_time_couplings_are_dense(system, block):
    """Test that pair interactions and spectral operators give the dense block of their group or field."""
    pattern = _problem(system).jacobian.get_pattern().toarray()
    assert pattern[:block, :block].all()


def _relative_error(problem, rng):
    """Return the relative Frobenius error of the exact Jacobian against central finite differences."""
    x = problem.initial_state + 0.1 * rng.random(problem.initial_state.size)
    p = problem.initial_constants
    exact = problem.jacobian.prepare(problem).apply(RunState(0.0, x, p)).values_.toarray()
    estimate = _finite_differences(problem, x, p)
    return np.linalg.norm(exact - estimate) / np.linalg.norm(estimate)


@pytest.mark.slow
def test_exact_jacobian_of_gray_scott():
    """Test that the exact Jacobian of Gray-Scott on a 64 by 64 lattice agrees with central finite differences."""
    problem = _problem(_gray_scott(shape=(64, 64), backend=NumpyBackend()))
    assert _relative_error(problem, np.random.default_rng(0)) < 1e-6


@pytest.mark.extra('finite-elements')
def test_exact_jacobian_of_mesh_with_reaction():
    """Test that the exact Jacobian of heat with a reaction on a mesh matches finite differences, fixed rows empty."""
    problem = _problem(_reactive_mesh())
    assert _relative_error(problem, np.random.default_rng(0)) < 1e-6
    jacobian = (
        problem.jacobian.prepare(problem).apply(RunState(0.0, problem.initial_state, problem.initial_constants)).values_
    )
    assert not jacobian[problem.constrained].nnz


def test_exact_jacobian_reads_the_constants_it_receives():
    """Test that the exact Jacobian is evaluated at the constants of the call."""
    problem = _problem(_fisher_line(20, 'zero-flux'))
    x, p = problem.initial_state, problem.initial_constants.copy()
    first = problem.jacobian.prepare(problem).apply(RunState(0.0, x, p)).values_.toarray()
    p[problem.constants.get_entry('line.D').indices] *= 2
    second = problem.jacobian.prepare(problem).apply(RunState(0.0, x, p)).values_.toarray()
    off = ~np.eye(20, dtype=bool)
    np.testing.assert_allclose(second[off], 2 * first[off])


def _callable_rate(t, values):
    """Return the decay of the line."""
    return -values['line.u']


def test_exact_jacobian_of_callable_law_raises():
    """Test that the exact Jacobian of a callable law raises an error naming the law and the automatic option."""
    system = _system(
        'line',
        lambda s: [DynamicLaw(target=s.get_value('line.u'), rate=_callable_rate)],
        {'u': 0.0},
        space=LatticeSpace(10),
    )
    problem = _problem(system)
    with pytest.raises(ValidationError, match=r"rate laws of laws hold callables.*jacobian='auto'"):
        problem.jacobian.prepare(problem)
    assert problem.jacobian.get_pattern().toarray().all()


def _nonlocal_line(law, size=40, u=0.0, **settings):
    """Return a field on a line of fixed zero edges whose state `u` changes at the rate `law(u)`."""
    space = LatticeSpace(size, spacing=1 / (size + 1), boundary='fixed')
    return _system(
        'line',
        lambda s: [DynamicLaw(target=s.get_value('line.u'), rate=law(s.get_value('line.u')))],
        {'u': u},
        space=space,
        **settings,
    )


def test_pattern_marks_inversions_dense_and_convolutions_within_their_radius():
    """Test that an inversion couples every site and a convolution of radius two the sites within two spacings."""
    inverted = _problem(_nonlocal_line(lambda u: partial(inverse_helmholtz(u, 1), 0), backend=NumpyBackend()))
    assert inverted.jacobian.get_pattern().toarray().all()
    system = _nonlocal_line(lambda u: convolve(u, 1 + displacement(0) ** 2, 2 / 41), backend=NumpyBackend())
    convolved = _problem(system)
    rows, columns = convolved.jacobian.get_pattern().nonzero()
    assert set(np.abs(rows - columns)) == {0, 1, 2}


def test_implicit_solver_agrees_with_explicit_on_screened_diffusion():
    """Test that BDF agrees with RK45 within 1e-6 on a diffusion relaxed by its screened inversion."""
    positions = np.arange(1, 41) / 41
    system = _nonlocal_line(
        lambda u: laplacian(u) / 100 + inverse_helmholtz(u, 3),
        u=np.sin(np.pi * positions) + 0.3 * np.sin(4 * np.pi * positions),
        backend=NumpyBackend(),
    )
    finals = [
        system.set_params(solver=ScipyODESolver(method, rtol=1e-10, atol=1e-12))
        .prepare()
        .simulate(horizon=_horizon(0.5, 0.5))
        .states[-1]
        for method in ('BDF', 'RK45')
    ]
    assert np.abs(finals[0] - finals[1]).max() < 1e-6
