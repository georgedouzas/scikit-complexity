"""Test the `_wolf_sheep` module of `skcomplex.systems.biology.ecology`."""

from skcomplex.systems.biology.ecology import WolfSheepSystem


def test_wolf_sheep_populations_change():
    """Test that the wolf and sheep counts change over 100 steps and are reported every frame."""
    trajectory = WolfSheepSystem(shape=(20, 20), random_state=0).prepare().simulate(horizon=100)
    for group in ('sheep', 'wolves'):
        counts = trajectory.get_values(f'{group}.count')
        assert len(counts) == 101
        assert len(set(counts.tolist())) > 1
    assert set(trajectory.get_values('grass.count').tolist()) == {400.0}


def test_wolf_sheep_without_reproduction_never_grows():
    """Test that with no reproduction, held by the lives of the animals, neither count ever grows."""
    system = WolfSheepSystem(shape=(10, 10), sheep_reproduction=0.0, wolf_reproduction=0.0, random_state=0)
    assert system.prepare().system_.get_params()['wolves_life__reproduction'] == 0.0
    trajectory = system.simulate(horizon=30)
    for group in ('sheep', 'wolves'):
        assert (trajectory.get_values(f'{group}.count')[1:] <= trajectory.get_values(f'{group}.count')[:-1]).all()
