"""Test the `_faults` module of `skcomplex.systems.physics.seismology`."""

import numpy as np

from skcomplex.systems.physics.seismology import EarthquakesSystem

from ...conftest import EventsObserver


def test_earthquakes_have_broad_sizes():
    """Test that the earthquake system records earthquakes of sizes spanning two decades."""
    observer = EventsObserver()
    EarthquakesSystem(shape=(30, 30), random_state=0).prepare().simulate(until=5000, dt=100, observers=[observer])
    sizes = np.asarray([event.size for event in observer.events_])
    assert sizes.min() == 1
    assert sizes.max() > 100
