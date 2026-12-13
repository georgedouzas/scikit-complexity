"""Test the `_spins` module of `skcomplex.systems.physics.statistical_mechanics`."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from skcomplex.core.engine.problems import Frame
from skcomplex.core.engine.solvers import MetropolisSolver
from skcomplex.core.engine.viz import ImageVisual, RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.systems.physics.statistical_mechanics import IsingSamplingInteraction, IsingSystem, PottsSystem, XYSystem
from skcomplex.systems.physics.statistical_mechanics._spins import PottsSamplingInteraction, XYSamplingInteraction

from ..common.spins.conftest import _run
from ..conftest import _run_default
from .conftest import magnetization

CRITICAL_TEMPERATURE = 2 / np.log(1 + np.sqrt(2))


def test_ising_sampling_orders_cold_and_disorders_hot():
    """Test that Ising spins stay magnetized far below the critical temperature and lose order far above it."""
    up = np.ones((12, 12))
    cold = _run(IsingSamplingInteraction('ising', target='sites', temperature=1.0), 'spin', {'spin': up})
    hot = _run(IsingSamplingInteraction('ising', target='sites', temperature=10.0), 'spin', {'spin': up})
    assert cold[-1].mean() > 0.9
    assert abs(hot[-20:].mean()) < 0.3


def test_ising_sampling_field_aligns_the_spins():
    """Test that a strong field turns spins that start down at a high temperature."""
    down = -np.ones((12, 12))
    spins = _run(IsingSamplingInteraction('ising', target='sites', h=5.0, temperature=2.0), 'spin', {'spin': down})
    assert spins[-1].mean() > 0.9


def test_potts_spins_take_only_their_states_and_order_cold():
    """Test that Potts spins stay within their `q` states and order into one state at a low temperature."""
    colors = np.random.default_rng(1).integers(0, 3, (12, 12)).astype(float)
    sampling = PottsSamplingInteraction('potts', target='sites', q=3, temperature=0.1)
    solver = MetropolisSolver(
        moves={'sites.color': 'random-value'},
        rule='heat-bath',
        values={'sites.color': (0.0, 1.0, 2.0)},
    )
    values = _run(sampling, 'color', {'color': colors}, solver)
    assert set(np.unique(values)) <= {0.0, 1.0, 2.0}
    assert np.bincount(values[-1].astype(int).ravel()).max() > 0.6 * values[-1].size


def test_aligned_xy_spins_stay_aligned_when_cold():
    """Test that aligned planar spins keep a large magnetization at a low temperature."""
    solver = MetropolisSolver(moves={'sites.theta': 'rotate'}, width=0.5)
    angles = _run(XYSamplingInteraction('xy', target='sites', temperature=0.1), 'theta', {}, solver)
    assert np.abs(np.exp(1j * angles[-1]).mean()) > 0.9


class Images:
    """Recording stand-in that keeps the images logged to it."""

    def __init__(self):
        self.images = []

    def log(self, path, archetype):
        """Keep a logged image with its path."""
        self.images.append((path, archetype))


@pytest.mark.slow
def test_ising_transition():
    """Test that the ensemble magnetisation of a 64 x 64 Ising lattice drops below one half between 2.2 and 2.4."""
    temperatures = [1.5, 2.0, 2.2, 2.4, 3.0, 3.5]
    result = sweep(
        lambda temperature: IsingSystem(shape=64, temperature=temperature, initial='up'),
        {'temperature': temperatures},
        replicates=4,
        scoring={'magnetization': magnetization},
        random_state=0,
        horizon=np.arange(21) * 50.0,
    )
    frame = pd.DataFrame({'temperature': result['param_temperature'], 'magnetization': result['score_magnetization']})
    means = frame.groupby('temperature')['magnetization'].mean().to_dict()
    assert means[2.2] > 0.5 > means[2.4]
    assert means[1.5] > 0.95
    assert means[3.5] < 0.1
    assert 2.2 < CRITICAL_TEMPERATURE < 2.4


@pytest.mark.parametrize('factory', [PottsSystem, XYSystem])
def test_cold_spin_systems_order(factory):
    """Test that the Potts and XY systems order at low temperature."""
    system = factory(shape=16, temperature=0.2, random_state=0)
    trajectory = _run_default(system, until=300, dt=100, solver=system.prepare().system_.solver)
    values = trajectory.states[-1]
    if factory is PottsSystem:
        assert np.bincount(values.astype(int)).max() > 0.8 * values.size
    else:
        assert np.abs(np.exp(1j * values).mean()) > 0.8


def test_lattices_log_images():
    """Test that a lattice state is logged as an image of the lattice shape."""
    recording = Images()
    trajectory = IsingSystem(shape=8, initial='up', random_state=0).prepare().simulate(horizon=np.arange(2.0))
    frame = Frame(0, 0.0, trajectory.states[-1], trajectory.parameters[-1], trajectory.problem)
    (
        ImageVisual(low=-1, high=1, path=trajectory.problem.elements[0].path, recording=recording)
        .prepare(trajectory.problem)
        .apply(frame)
    )
    ((path, image),) = recording.images
    assert path == 'spins/spin'
    assert type(image).__name__ == 'Image'


def test_lattice_recording_is_saved(tmp_path):
    """Test that a lattice system streams to a recording with one image per frame."""
    observer = RerunObserver('ising', save_path=tmp_path / 'ising.rrd')
    IsingSystem(shape=16, random_state=0).prepare().simulate(observers=[observer], horizon=5)
    assert observer.logged_frames_ == 6
    assert (tmp_path / 'ising.rrd').stat().st_size > 0


def test_ising_runs_on_an_odd_periodic_lattice():
    """Test that an Ising system of odd side samples its spins in a random order instead of a checkerboard."""
    trajectory = IsingSystem(shape=9, temperature=2.0, random_state=0).prepare().simulate(horizon=2)
    assert trajectory.get_values('spins.spin').shape == (3, 81)


def test_ising_names_the_solver_setting_when_its_checkerboard_cannot_run():
    """Test that an explicit checkerboard on an odd periodic lattice raises an error naming the solver setting."""
    solver = MetropolisSolver(moves={'spins.spin': 'flip'}, schedule='checkerboard')
    with pytest.raises(ValidationError, match=r"solver=MetropolisSolver\(moves=\.\.\., schedule='random-sequential'\)"):
        IsingSystem(shape=9, solver=solver).prepare()


def test_ising_records_the_energy_of_all_up_spins():
    """Test that the energy of all up Ising spins is `-2 J` per site minus the field term."""
    system = IsingSystem(shape=8, J=1.0, h=0.3, initial='up', temperature=0.1, random_state=0)
    energy = system.prepare().simulate(horizon=2).get_values('energy')
    assert energy.shape == (3,)
    assert energy[0] == pytest.approx(-2 * 64 - 0.3 * 64)


def test_ising_energy_is_symmetric_under_a_global_flip():
    """Test that an Ising configuration and its global flip have the same energy without a field."""
    trajectory = IsingSystem(shape=8, h=0.0, random_state=0).prepare().simulate(horizon=0)
    spins = trajectory.get_values('spins.spin')[0]
    flipped = IsingSystem(shape=8, h=0.0, random_state=0).prepare({'spins.spin': -spins}).simulate(horizon=0)
    assert flipped.get_values('energy')[0] == pytest.approx(trajectory.get_values('energy')[0])


def test_ising_energy_matches_the_rolled_lattice():
    """Test that the Ising energy is the sum over the right and lower neighbours of every site."""
    trajectory = IsingSystem(shape=6, J=0.5, h=0.2, random_state=0).prepare().simulate(horizon=0)
    spins = trajectory.get_values('spins.spin')[0].reshape(6, 6)
    bonds = (spins * np.roll(spins, 1, axis=0)).sum() + (spins * np.roll(spins, 1, axis=1)).sum()
    assert trajectory.get_values('energy')[0] == pytest.approx(-0.5 * bonds - 0.2 * spins.sum())


def test_potts_and_xy_record_their_energy():
    """Test that the Potts energy counts like neighbours and the XY energy sums the cosines of neighbours."""
    potts = PottsSystem(shape=6, q=3, J=2.0, random_state=0).prepare().simulate(horizon=0)
    colors = potts.get_values('spins.color')[0].reshape(6, 6)
    like = sum((colors == np.roll(colors, 1, axis=axis)).sum() for axis in (0, 1))
    assert potts.get_values('energy')[0] == pytest.approx(-2.0 * like)
    xy = XYSystem(shape=6, random_state=0).prepare().simulate(horizon=0)
    angles = xy.get_values('spins.theta')[0].reshape(6, 6)
    cosines = sum(np.cos(angles - np.roll(angles, 1, axis=axis)).sum() for axis in (0, 1))
    assert xy.get_values('energy')[0] == pytest.approx(-cosines)


def test_ising_on_a_graph_orders_at_low_temperature():
    """Test that the Ising system on a random 4-regular graph of 1000 nodes orders at 1.0 and not at 6.0."""
    graph = nx.random_regular_graph(4, 1000, seed=0)
    result = sweep(
        lambda temperature: IsingSystem(graph=graph, temperature=temperature, initial='up'),
        {'temperature': [1.0, 6.0]},
        replicates=4,
        scoring={'magnetization': magnetization},
        random_state=0,
        horizon=np.arange(21) * 20.0,
    )
    frame = pd.DataFrame({'temperature': result['param_temperature'], 'magnetization': result['score_magnetization']})
    means = frame.groupby('temperature')['magnetization'].mean().to_dict()
    assert means[1.0] > 0.9
    assert means[6.0] < 0.1


def test_ising_energy_on_a_graph_sums_its_edges():
    """Test that the energy of Ising spins on a graph sums the products of the spins at the ends of every edge."""
    graph = nx.petersen_graph()
    trajectory = IsingSystem(graph=graph, J=0.5, h=0.2, random_state=0).prepare().simulate(horizon=0)
    spins = trajectory.get_values('spins.spin')[0]
    bonds = sum(spins[first] * spins[second] for first, second in graph.edges)
    assert trajectory.get_values('energy')[0] == pytest.approx(-0.5 * bonds - 0.2 * spins.sum())


@pytest.mark.parametrize(
    ('settings', 'name'),
    [
        ({'shape': 0}, 'shape'),
        ({'initial': 'down'}, 'initial'),
        ({'sampler': 'gibbs'}, 'sampler'),
        ({'graph': 3}, 'graph'),
    ],
)
def test_ising_rejects_invalid_parameters(settings, name):
    """Test that an invalid parameter raises an error naming the system and the parameter."""
    with pytest.raises(ValidationError, match=f"The {name} of IsingSystem 'system'"):
        IsingSystem(**settings).prepare()
