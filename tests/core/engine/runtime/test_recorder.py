"""Test the `_recorder` module of `skcomplex.core.engine.runtime`."""

import numpy as np
import pytest

from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.runtime import RecorderObserver
from skcomplex.core.errors import SimulationError
from skcomplex.core.systems import System
from skcomplex.systems.biology.common.populations import PopulationElement
from skcomplex.systems.biology.epidemiology import SIRSystem


def _held(x: float = 1.0) -> System:
    """Return a population `a` whose rate is zero, so it holds its value at every frame."""
    hold = Interaction('hold', roles={'target': 'a'}, laws=lambda s: [RateLaw(s.target.x.diff(s.t), 0)])
    return System(elements=[PopulationElement('a', x=x)], interactions=[hold])


def test_recorder_builds_the_trajectory_of_its_frames():
    """Test that a recorder keeps every frame of a run and reads them as a trajectory."""
    recorder = RecorderObserver()
    _held(2.0).prepare().simulate(observers=[recorder], horizon=np.arange(3.0))
    assert len(recorder.frames_) == 3
    assert recorder.trajectory_.times.tolist() == [0.0, 1.0, 2.0]
    assert recorder.trajectory_.get_values('a.x').tolist() == [2.0, 2.0, 2.0]


def test_recorder_keeps_one_row_of_parameters_that_stay_the_same():
    """Test that frames share unchanged parameters, so large constant parameters take no memory per frame."""
    recorder = RecorderObserver()
    SIRSystem(random_state=0).prepare().simulate(observers=[recorder], horizon=np.arange(3.0))
    parameters = recorder.trajectory_.parameters
    assert parameters.shape[0] == 3
    assert parameters.shape[1] > 0
    assert np.shares_memory(parameters[0], parameters[2])


def test_recorder_without_a_problem_raises():
    """Test that reading the trajectory of a recorder that never ran raises an error."""
    with pytest.raises(SimulationError, match='has not received a problem'):
        _ = RecorderObserver().trajectory_
