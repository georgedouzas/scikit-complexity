"""Share the helpers and fixtures of the tests below this directory."""

from collections.abc import Callable, Mapping
from types import SimpleNamespace

import numpy as np
from sklearn.base import clone

from skcomplex.engine.solvers import ScipyODESolver
from skcomplex.systems import Element, Interaction, System

PRECISE = ScipyODESolver(rtol=1e-10, atol=1e-12)

Laws = Callable[[SimpleNamespace], list[object]]


def get_run(element: Element, laws: Laws, horizon: object, solver: object = 'auto') -> tuple[System, np.ndarray, list]:
    """Return a prepared system of one element and one interaction, its values over a run, and its events."""
    system = System(
        components=[element, Interaction('i', roles={'target': element.label}, laws=laws)],
        solver=solver,
        random_state=0,
    ).prepare()
    trajectory = system.simulate(horizon=horizon)
    names = [name for name in element.get_params(deep=False)['states'] if name != 'n_members']
    run = np.column_stack(
        [
            np.asarray(trajectory.get_values(f'{element.label}.{name}'), dtype=float).reshape(len(trajectory.times), -1)
            for name in names
        ],
    )
    return system, run, [event.time for event in trajectory.events]


def check_same_run(element: Element, old: Laws, new: Laws, horizon: object, solver: object = 'auto') -> None:
    """Check that the laws of the two kinds give the same form, solver, and run, and that the run changes."""
    system, run, events = get_run(element, old, horizon, solver)
    lowered, lowered_run, lowered_events = get_run(
        clone(element),
        new,
        horizon,
        solver if isinstance(solver, str) else clone(solver),
    )
    assert lowered.form_ == system.form_
    assert type(lowered.solver_) is type(system.solver_)
    states = element.get_params(deep=False)['states']
    start = np.concatenate([np.ravel(value) for name, value in states.items() if name != 'n_members'])
    assert np.ptp(run) > 0 if len(run) > 1 else not np.allclose(run[0], start)
    np.testing.assert_allclose(lowered_run, run)
    assert lowered_events == events


class MassElement(Element):
    """Mass at the position `x` with the mass `m`, whose velocity is the value `x'`."""

    def __init__(
        self,
        label: str,
        *,
        x: float = 1.0,
        m: float = 2.0,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.x = x
        self.m = m
