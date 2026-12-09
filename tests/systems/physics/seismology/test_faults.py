"""Test the `_faults` module of `skcomplex.systems.physics.seismology`."""

import numpy as np

from skcomplex.systems.physics.seismology import EarthquakesSystem

from ....conftest import _horizon
from ...conftest import EventsObserver


def test_earthquakes_have_broad_sizes():
    """Test that the earthquake system records earthquakes of sizes spanning two decades."""
    observer = EventsObserver()
    EarthquakesSystem(shape=(30, 30), random_state=0).prepare().simulate(
        observers=[observer],
        horizon=_horizon(5000, 100),
    )
    sizes = np.asarray([event.size for event in observer.events_])
    assert sizes.min() == 1
    assert sizes.max() > 100
