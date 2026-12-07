"""Share the helper of the synchronization system tests."""

import math

import numpy as np
import numpy.typing as npt

from skcomplex.core.engine.problems import Problem
from skcomplex.core.systems import BaseSystem


def _random_drift(system: BaseSystem) -> tuple[Problem, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the phases at a random state and the drift of a phase system there."""
    problem = system.prepare().system_._problem
    assert isinstance(problem, Problem)
    state = problem.initial_state.copy()
    state[:] = np.random.default_rng(3).uniform(0, 2 * math.pi, state.size)
    assert problem.drift is not None
    return problem, state, problem.drift(0.0, state, problem.initial_parameters)
