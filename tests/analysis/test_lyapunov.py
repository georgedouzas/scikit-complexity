"""Test the Lyapunov exponents: spectra of flows and maps, their invariants, and the largest exponent of data."""

import math
import time
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from sage.all__sagemath_symbolics import abs_symbolic
from scipy.integrate import solve_ivp

from skcomplex.analysis import lyapunov
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.errors import AnalysisError
from skcomplex.systems import Element, Interaction, System

from ..conftest import _logistic_map, _lorenz
from .conftest import _kuramoto_sivashinsky, _van_der_pol


def _spectrum(source, **settings):
    """Return the Lyapunov exponents of a system."""
    return lyapunov(source, **settings).exponents


def _henon_map(a: float = 1.4, b: float = 0.3) -> System:
    """Return the Hénon map `x' = 1 - a x^2 + y`, `y' = b x` of the element `map`."""
    henon = Interaction(
        'henon',
        roles={'target': 'map'},
        constants={'a': a, 'b': b},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('map.x'),
                update=1 - s.get_value('a') * s.get_value('map.x') ** 2 + s.get_value('map.y'),
            ),
            DynamicLaw(target=s.get_value('map.y'), update=s.get_value('b') * s.get_value('map.x')),
        ],
    )
    return System(components=[Element('map', values={'x': 0.0, 'y': 0.0}), henon])


def _rossler_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the Rössler flow `x' = -omega y - z`, `y' = omega x + a y`, `z' = b + z (x - c)`."""
    x, y, z = s.get_value('rossler.x'), s.get_value('rossler.y'), s.get_value('rossler.z')
    return [
        DynamicLaw(target=x, rate=-s.get_value('omega') * y - z),
        DynamicLaw(target=y, rate=s.get_value('omega') * x + s.get_value('a') * y),
        DynamicLaw(target=z, rate=s.get_value('b') + z * (x - s.get_value('c'))),
    ]


def _rossler() -> System:
    """Return the Rössler flow of the element `rossler`."""
    flow = Interaction(
        'flow',
        roles={'target': 'rossler'},
        constants={'omega': 1.0, 'a': 0.2, 'b': 0.2, 'c': 5.7},
        laws=_rossler_laws,
    )
    return System(components=[Element('rossler', values={'x': 1.0, 'y': 1.0, 'z': 1.0}), flow])


def _jerk_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return Sprott's jerk equation, the third derivative `-A x'' - x' + |x| - 1` of `x`."""
    x, t = s.get_value('jerk.x'), s.get_value('time')
    return [DynamicLaw(target=x.diff(t, 3), rate=-s.get_value('A') * x.diff(t, 2) - x.diff(t) + abs_symbolic(x) - 1)]


def _sprott_jerk(A: float = 0.6) -> System:
    """Return Sprott's jerk equation of the element `jerk`."""
    jerk = Element('jerk', values={'x': 0.0, "x'": 0.0, "x''": 1.0})
    law = Interaction('jerk_law', roles={'target': 'jerk'}, constants={'A': A}, laws=_jerk_laws)
    return System(components=[jerk, law])


def _lorenz_states(rho: float, step: float, duration: float) -> np.ndarray:
    """Return states of the Lorenz-63 flow every `step` after a transient of 100, one row per sample."""

    def drift(_, state):
        x, y, z = state
        return [10 * (y - x), x * (rho - z) - y, x * y - 8 / 3 * z]

    times = np.arange(100, 100 + duration, step)
    solution = solve_ivp(drift, (0, times[-1]), [1, 1, 1], t_eval=times, rtol=1e-9, atol=1e-9)
    return solution.y.T


def _decay(size: int) -> System:
    """Return a group of members that each decay at the rate `x + x^3`."""
    return System(
        components=[
            Element('group', values={'x': np.linspace(1.0, 2.0, size)}, n_members=size),
            Interaction(
                'decay',
                roles={'target': 'group'},
                laws=lambda s: [
                    DynamicLaw(
                        target=s.get_value('group.x').diff(s.get_value('time')),
                        rate=-s.get_value('group.x') - s.get_value('group.x') ** 3,
                    ),
                ],
            ),
        ],
    )


def _logistic(r: float, size: int) -> np.ndarray:
    """Return iterates of the logistic map after a transient of 500."""
    values = np.empty(size + 500)
    values[0] = 0.3
    for t in range(1, values.size):
        values[t] = r * values[t - 1] * (1 - values[t - 1])
    return values[500:]


@pytest.mark.slow
def test_lorenz_largest_exponent():
    """Test that the largest exponent of Lorenz-63 with the standard constants is within 0.05 of 0.906."""
    exponents = _spectrum(_lorenz())
    assert exponents[0] == pytest.approx(0.906, abs=0.05)
    assert exponents[1] == pytest.approx(0.0, abs=0.02)
    assert exponents.sum() == pytest.approx(-(10 + 1 + 8 / 3), abs=0.05)


@pytest.mark.slow
def test_logistic_map_at_four():
    """Test that the logistic map at r = 4 has exponent ln 2 within 0.01."""
    assert _spectrum(_logistic_map(r=4.0), kind_params={'until': 100_000})[0] == pytest.approx(np.log(2), abs=0.01)


@pytest.mark.slow
def test_henon_map_spectrum():
    """Test that the Hénon map's exponents match the published 0.419 and -1.62."""
    exponents = _spectrum(_henon_map(), kind_params={'until': 100_000})
    assert exponents == pytest.approx([0.419, -1.623], abs=0.01)


@pytest.mark.slow
def test_limit_cycle_is_not_chaotic():
    """Test that the Van der Pol limit cycle has a largest exponent of 0, not a positive one."""
    exponents = _spectrum(_van_der_pol(), kind_params={'n_exponents': 1, 'until': 500})
    assert exponents[0] == pytest.approx(0.0, abs=0.01)


@pytest.mark.benchmark
def test_sweep_of_a_map_reuses_its_compiled_tangent_dynamics():
    """Test that ten spectra of the logistic map after a first call take under a second and match fresh values."""
    _spectrum(_logistic_map(r=3.9), kind_params={'until': 2000})
    rates = np.linspace(3.5, 4.0, 10)
    start = time.perf_counter()
    exponents = [_spectrum(_logistic_map(r=r), kind_params={'until': 2000})[0] for r in rates]
    assert time.perf_counter() - start < 1.0
    assert exponents[-1] == pytest.approx(_spectrum(_logistic_map(r=4.0), kind_params={'until': 2000})[0])


@pytest.mark.slow
def test_laws_with_absolute_values_have_a_spectrum():
    """Test that the Sprott jerk system, with an absolute value, has three exponents.

    The three exponents of its law are finite and of negative sum.
    """
    exponents = _spectrum(_sprott_jerk(), kind_params={'until': 200})
    assert exponents.shape == (3,)
    assert np.all(np.isfinite(exponents))
    assert exponents.sum() < 0


@pytest.mark.slow
def test_kolmogorov_sinai_entropy_of_a_map_and_a_flow():
    """Test that the logistic map at r = 4 gives ln 2 and the Lorenz flow 0.906."""
    logistic = lyapunov(_logistic_map(r=4.0, x=0.3), kind_params={'until': 20_000, 'dt': 1})
    flow = lyapunov(_lorenz(), kind_params={'until': 500})
    assert logistic.kolmogorov_sinai_entropy == pytest.approx(math.log(2), abs=0.01)
    assert flow.kolmogorov_sinai_entropy == pytest.approx(0.906, abs=0.05)


@pytest.mark.slow
def test_kaplan_yorke_dimension_of_a_map_and_a_flow():
    """Test that the Hénon map gives 1.26 and the Lorenz flow 2.06, and that exponents pass through as a spectrum."""
    henon = lyapunov(_henon_map(), kind_params={'until': 20_000, 'dt': 1})
    flow = lyapunov(_lorenz(), kind_params={'until': 500})
    assert henon.kaplan_yorke_dimension == pytest.approx(1.26, abs=0.02)
    assert flow.kaplan_yorke_dimension == pytest.approx(2.06, abs=0.03)
    assert lyapunov([-1.0, -2.0]).kaplan_yorke_dimension == 0
    assert lyapunov([0.5, 0.0]).kaplan_yorke_dimension == 2


@pytest.mark.slow
@pytest.mark.extra('analysis')
def test_largest_lyapunov_exponent_from_data():
    """Test the largest exponents of the logistic map at r = 4 and of the Lorenz x from recorded series."""
    logistic = lyapunov(
        _logistic(4.0, 10_000),
        kind='largest',
        kind_params={'dimension': 2, 'trajectory_length': 4, 'min_separation': 10},
    )
    assert logistic.exponents[0] == pytest.approx(math.log(2), abs=0.1)
    series = _lorenz_states(28.0, 0.05, 300.0)[:6000, 0]
    flow = lyapunov(
        series,
        kind='largest',
        kind_params={'dt': 0.05, 'dimension': 5, 'delay': 2, 'trajectory_length': 60, 'min_separation': 30, 'skip': 10},
    )
    assert flow.exponents[0] == pytest.approx(0.906, abs=0.15)


@pytest.mark.slow
@pytest.mark.parametrize('size', [3, 100])
def test_spectrum_of_a_group_below_and_above_the_member_limit(size):
    """Test that a group of decaying members has exponents of -1, written out or from the backend Jacobian."""
    exponents = _spectrum(_decay(size), kind_params={'n_exponents': 3, 'until': 20})
    assert exponents == pytest.approx([-1.0, -1.0, -1.0], abs=0.01)


@pytest.mark.slow
def test_spectrum_of_a_spectral_field_with_the_default_modes():
    """Test that Kuramoto Sivashinsky with its 128 modes gives finite exponents in decreasing order."""
    exponents = _spectrum(_kuramoto_sivashinsky(), kind_params={'n_exponents': 2, 'until': 1, 'transient': 0})
    assert exponents.shape == (2,)
    assert np.all(np.isfinite(exponents))
    assert exponents[0] >= exponents[1]


@pytest.mark.slow
def test_largest_exponent_of_kuramoto_sivashinsky_at_length_22():
    """Test that Kuramoto Sivashinsky on a line of length 22 has a largest exponent near 0.04."""
    system = _kuramoto_sivashinsky(n_modes=24, length=22.0)
    exponents = _spectrum(system, kind_params={'n_exponents': 1, 'until': 200, 'dt': 0.02, 'transient': 50})
    assert exponents[0] == pytest.approx(0.04, abs=0.02)


def test_settings_the_kind_ignores_are_rejected():
    """Test that an embedding setting of the spectrum is rejected, with the settings it reads."""
    with pytest.raises(AnalysisError, match="does not read 'dimension'"):
        lyapunov([0.5, 0.0], kind_params={'dimension': 4})


def _master_stability(source, **settings):
    """Return the master stability function of a system."""
    return lyapunov(source, kind='master-stability', kind_params=settings)


def test_lyapunov_master_stability_missing_settings():
    """Test that the master stability function without a coupling or without values of it names the missing one."""
    with pytest.raises(AnalysisError, match="'coupling'"):
        _master_stability(_lorenz(), alphas=[0.0])
    with pytest.raises(AnalysisError, match="'alphas'"):
        _master_stability(_lorenz(), coupling=np.eye(3))


@pytest.mark.slow
def test_lyapunov_master_stability_names_and_matrix_agree():
    """Test that the names of the coupled components give the matrix with ones on them."""
    settings = {'alphas': [0.0, 1.0], 'until': 50, 'transient': 5}
    named = _master_stability(_rossler(), coupling=['rossler.x'], **settings)
    matrix = _master_stability(_rossler(), coupling=np.diag([1, 0, 0]), **settings)
    np.testing.assert_allclose(named.exponents, matrix.exponents, atol=1e-12)
    assert named.alphas.tolist() == [0.0, 1.0]


def test_lyapunov_master_stability_rejects_matrix_of_the_wrong_size():
    """Test that a coupling matrix of another size names the size and the components it needs."""
    with pytest.raises(AnalysisError, match=r'3 by 3.*rossler\.x, rossler\.y, rossler\.z'):
        _master_stability(_rossler(), coupling=np.eye(2), alphas=[0.0])
    with pytest.raises(AnalysisError, match=r'rossler\.w'):
        _master_stability(_rossler(), coupling=['rossler.w'], alphas=[0.0])


@pytest.mark.slow
def test_lyapunov_master_stability_identity_shifts_the_spectrum():
    """Test that the identity coupling of the Lorenz flow shifts its largest exponent by the coupling."""
    result = _master_stability(_lorenz(), coupling=np.eye(3), alphas=[0.0, 1.0, 2.0])
    assert result.exponents == pytest.approx([0.906, -0.094, -1.094], abs=0.05)
    assert result.kaplan_yorke_dimension is None
    assert result.kolmogorov_sinai_entropy is None


@pytest.mark.slow
def test_lyapunov_master_stability_compiles_once(monkeypatch):
    """Test that a sweep of 50 couplings after one call compiles nothing and matches single calls."""
    settings = {'coupling': ['rossler.x'], 'until': 20, 'transient': 2}
    _master_stability(_rossler(), alphas=[0.0], **settings)
    compiled = []
    original = numba.njit
    monkeypatch.setattr(numba, 'njit', lambda *args, **kwargs: compiled.append(args) or original(*args, **kwargs))
    alphas = np.linspace(0.0, 10.0, 50)
    sweep = _master_stability(_rossler(), alphas=alphas, **settings)
    assert not compiled
    for index in (0, 17, 49):
        single = _master_stability(_rossler(), alphas=[alphas[index]], **settings)
        assert sweep.exponents[index] == pytest.approx(single.exponents[0], abs=1e-12)


@pytest.mark.slow
def test_lyapunov_master_stability_of_coupled_maps():
    """Test that the logistic map coupled through its own derivative loses the logarithm of one minus the coupling."""
    result = _master_stability(
        _logistic_map(r=4.0),
        coupling=lambda x: [[4 - 8 * x[0]]],
        alphas=[0.0, 0.5],
        until=100_000,
    )
    assert result.exponents == pytest.approx([np.log(2), 0.0], abs=0.01)


@pytest.mark.slow
def test_lyapunov_master_stability_of_the_rossler_flow():
    """Test that the Rössler flow coupled through x is stable at coupling 1 and unstable at 0 and 10."""
    settings = {'until': 300, 'transient': 50}
    largest = _spectrum(_rossler(), kind_params={'n_exponents': 1, **settings})[0]
    result = _master_stability(_rossler(), coupling=['rossler.x'], alphas=[0.0, 1.0, 10.0], **settings)
    assert result.exponents[0] == pytest.approx(largest, abs=0.03)
    assert result.exponents[1] < -0.2
    assert result.exponents[2] > 0.05
