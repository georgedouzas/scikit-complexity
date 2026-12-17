"""Test the delay embedding analysis and its choice of delay and dimension."""

import multiprocessing

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from skcomplex.core.analysis import EmbeddingResult, embedding
from skcomplex.core.errors import AnalysisError

WITHOUT_KEDM = """
import sys
sys.modules['kedm'] = None
import numpy as np
from skcomplex.core.analysis import embedding
from skcomplex.core.errors import AnalysisError
series = np.random.default_rng(0).random(200)
for kind, source in (('prediction', series), ('cross-mapping', np.column_stack([series, series[::-1]]))):
    try:
        embedding(source, kind=kind, delay=1, kind_params={'dimension': 2})
    except AnalysisError as error:
        assert 'kEDM' in str(error) and 'Linux on x86_64 and macOS on arm64' in str(error), str(error)
    else:
        raise AssertionError(kind)
assert embedding(series, delay=1, kind_params={'dimension': 2}).points.shape == (199, 2)
"""
WITHOUT_ANALYSIS_EXTRA = """
import sys

class Blocker:
    hidden = {'antropy', 'ordpy', 'nolds', 'powerlaw', 'ennemi', 'mrestimator', 'pydtmc', 'dit', 'igraph', 'kedm'}

    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in self.hidden:
            raise ImportError(f'{name} is hidden')
        return None

sys.meta_path.insert(0, Blocker())
import numpy as np
from skcomplex.core.analysis import embedding
from skcomplex.core.errors import MissingExtraError
series = np.random.default_rng(0).random(200)
for kind, source in (('prediction', series), ('cross-mapping', np.column_stack([series, series[::-1]]))):
    try:
        embedding(source, kind=kind, delay=1, kind_params={'dimension': 2})
    except MissingExtraError as error:
        message = str(error)
        assert "'analysis'" in message and "pip install 'scikit-complexity[analysis]'" in message, message
    else:
        raise AssertionError(kind)
assert embedding(series, delay=1, kind_params={'dimension': 2}).points.shape == (199, 2)
assert not Blocker.hidden & set(sys.modules)
"""


def _embedding(kind: str, source: object, **settings: object) -> EmbeddingResult:
    """Return the embedding analysis of a source for one kind, the kind settings apart from the shared ones."""
    names = ('delay', 'max_delay', 'max_dimension', 'n_bins')
    shared = {name: settings.pop(name) for name in names if name in settings}
    return embedding(source, kind=kind, kind_params=settings, **shared)


def _lorenz_states(rho: float, step: float, duration: float) -> np.ndarray:
    """Return states of the Lorenz-63 flow every `step` after a transient of 100, one row per sample."""

    def drift(_, state):
        x, y, z = state
        return [10 * (y - x), x * (rho - z) - y, x * y - 8 / 3 * z]

    times = np.arange(100, 100 + duration, step)
    solution = solve_ivp(drift, (0, times[-1]), [1, 1, 1], t_eval=times, rtol=1e-9, atol=1e-9)
    return solution.y.T


def _henon(size: int) -> np.ndarray:
    """Return iterates of the Hénon map after a transient of 100, one row per iterate."""
    points = np.empty((size + 100, 2))
    x, y = 0.1, 0.0
    for index in range(points.shape[0]):
        x, y = 1 - 1.4 * x * x + y, 0.3 * x
        points[index] = x, y
    return points[100:]


@pytest.mark.slow
def test_embed_lorenz():
    """Test that 20,000 samples of the Lorenz x every 0.01 give a delay between 0.10 and 0.25 and dimension 3."""
    embedding = _embedding('delay', _lorenz_states(28.0, 0.01, 200.0)[:20_000, 0], max_delay=60)
    assert 0.10 <= embedding.delay * 0.01 <= 0.25
    assert embedding.dimension == 3
    assert embedding.points.shape[1] == 3
    assert embedding.mutual_information.size == 61


def test_embed_map():
    """Test that 10,000 iterates of the Hénon x give dimension 2."""
    assert _embedding('delay', _henon(10_000)[:, 0], delay=1).dimension == 2


def test_false_nearest_neighbors_of_a_sine():
    """Test that a sine has no false neighbours from dimension 2."""
    fractions = _embedding('false-nearest-neighbors', np.sin(np.arange(3000) * 0.05), delay=30, max_dimension=3)
    assert fractions.false_neighbors.round(2).tolist()[1:] == [0.0, 0.0]


def test_delay_embedding_rejects_short_series_and_several_series():
    """Test that a series too short for one vector, a dimension never reached, and several series raise errors."""
    with pytest.raises(AnalysisError, match='no delay vector'):
        _embedding('delay', [1.0, 2.0], dimension=3, delay=2)
    with pytest.raises(AnalysisError, match='No dimension up to 1'):
        _embedding('delay', np.random.default_rng(0).standard_normal(500), delay=1, max_dimension=1)
    with pytest.raises(AnalysisError, match='Pick one'):
        _embedding('delay', np.zeros((10, 2)), delay=1, dimension=1)


def test_unknown_kind_and_ignored_setting():
    """Test that an unknown kind and a setting the kind ignores raise errors."""
    with pytest.raises(AnalysisError, match='delay, false-nearest-neighbors'):
        embedding([0, 1, 0, 1], kind='unknown')
    with pytest.raises(AnalysisError, match="does not read 'ratio'"):
        embedding([0, 1, 0, 1], kind='delay', kind_params={'ratio': 5.0})


def _logistic(size: int, start: float = 0.3) -> np.ndarray:
    """Return iterates of the logistic map at r = 4."""
    series = np.empty(size)
    series[0] = start
    for step in range(1, size):
        series[step] = 4 * series[step - 1] * (1 - series[step - 1])
    return series


def _coupled_logistic(size: int) -> np.ndarray:
    """Return iterates of a logistic map `x` that drives a logistic map `y`, one column each."""
    states = np.empty((size, 2))
    states[0] = 0.4, 0.2
    for step in range(1, size):
        x, y = states[step - 1]
        states[step] = x * (3.8 - 3.8 * x), y * (3.5 - 3.5 * y - 0.1 * x)
    return states


@pytest.mark.extra('analysis')
def test_embedding_prediction_matches_kedm():
    """Test that the skill of every horizon is the skill of kEDM on the test share aligned to the last coordinate."""
    kedm = pytest.importorskip('kedm', reason='kEDM has no wheel for this platform')
    series = _logistic(400)
    result = _embedding('prediction', series, delay=2, dimension=3, horizons=4)
    library, test = series[:200].astype(np.float32), series[200:].astype(np.float32)
    expected = [kedm.eval_simplex(library, test, E=3, tau=2, Tp=horizon) for horizon in range(1, 5)]
    assert result.horizons.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(result.skill, expected, atol=1e-5)
    assert result.error.shape == (4,)


@pytest.mark.extra('analysis')
def test_embedding_prediction_loses_skill_on_chaos():
    """Test that the prediction of the logistic map is near perfect at horizon 1 and lost by horizon 20."""
    pytest.importorskip('kedm', reason='kEDM has no wheel for this platform')
    result = _embedding('prediction', _logistic(2000), delay=1, dimension=2, horizons=20)
    assert result.skill[0] > 0.99
    assert result.skill[19] < 0.2
    assert result.error[0] < result.error[19]


@pytest.mark.extra('analysis')
def test_embedding_prediction_has_no_skill_on_noise():
    """Test that white noise has no prediction skill at any horizon."""
    pytest.importorskip('kedm', reason='kEDM has no wheel for this platform')
    noise = np.random.default_rng(0).standard_normal(2000)
    result = _embedding('prediction', noise, delay=1, dimension=2, horizons=5)
    assert np.all(np.abs(result.skill) < 0.1)


def test_embedding_prediction_rejects_settings():
    """Test that a horizon below 1 and a test share outside (0, 1) raise errors naming the setting."""
    with pytest.raises(AnalysisError, match='horizons'):
        _embedding('prediction', _logistic(200), delay=1, dimension=2, horizons=0)
    for share in (0.0, 1.0):
        with pytest.raises(AnalysisError, match=r'test.*\(0, 1\)'):
            _embedding('prediction', _logistic(200), delay=1, dimension=2, test=share)


def test_embedding_rejects_exclusion():
    """Test that a Theiler window is no setting of prediction or of cross mapping."""
    with pytest.raises(AnalysisError, match=r"does not read 'exclusion'.*'horizons'"):
        _embedding('prediction', _logistic(200), delay=1, exclusion=5)
    with pytest.raises(AnalysisError, match=r"does not read 'exclusion'.*'library_sizes'"):
        _embedding('cross-mapping', _coupled_logistic(200), delay=1, exclusion=5)


@pytest.mark.slow
@pytest.mark.extra('analysis')
def test_embedding_without_kedm():
    """Test that prediction and cross mapping raise an error naming kEDM and its platforms when it is missing."""
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(WITHOUT_KEDM,))
    process.start()
    process.join()
    assert process.exitcode == 0


@pytest.mark.extra('analysis')
def test_embedding_cross_mapping_same_seed():
    """Test that the same seed gives the same skill of cross mapping, NaN on the diagonal."""
    pytest.importorskip('kedm', reason='kEDM has no wheel for this platform')
    data = _coupled_logistic(300)
    results = [
        embedding(data, kind='cross-mapping', delay=1, kind_params={'dimension': 2}, random_state=3) for _ in range(2)
    ]
    np.testing.assert_array_equal(results[0].skill, results[1].skill)
    assert results[0].skill.shape == (2, 2, results[0].library_sizes.size)
    assert np.isnan(results[0].skill[0, 0]).all()
    assert results[0].library_sizes[0] == 5
    assert results[0].library_sizes[-1] == 300


def test_embedding_cross_mapping_rejects_one_series():
    """Test that cross mapping asks for two or more series."""
    with pytest.raises(AnalysisError, match='two or more series'):
        _embedding('cross-mapping', _logistic(200), delay=1, dimension=2)


@pytest.mark.extra('analysis')
def test_embedding_cross_mapping_reads_drive_from_response():
    """Test that the embedding of the response estimates the drive and the embedding of the drive does not."""
    pytest.importorskip('kedm', reason='kEDM has no wheel for this platform')
    sizes = [20, 100, 300, 600, 900]
    result = embedding(
        _coupled_logistic(1000),
        kind='cross-mapping',
        delay=1,
        kind_params={'dimension': 2, 'library_sizes': sizes},
        random_state=0,
    )
    assert result.library_sizes.tolist() == sizes
    assert result.skill[0, 1, -1] > 0.9
    assert result.skill[0, 1, -1] - result.skill[0, 1, 0] >= 0.5
    assert result.skill[1, 0, -1] < 0.2


@pytest.mark.slow
def test_embedding_without_the_analysis_extra():
    """Test that prediction and cross mapping name the extra analysis and its install command in the core install."""
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(WITHOUT_ANALYSIS_EXTRA,))
    process.start()
    process.join()
    assert process.exitcode == 0
