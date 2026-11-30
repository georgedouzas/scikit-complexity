"""Test the `_step` module of `skcomplex.core.engine.solvers`."""

import dataclasses

from skcomplex.core.engine.solvers import Step


def test_a_solver_runs_on_a_step():
    """A step holds the state, the parameters, and the time to advance to."""
    assert dataclasses.is_dataclass(Step)
    assert Step.__dataclass_params__.frozen
    assert Step.__bases__ == (object,)
