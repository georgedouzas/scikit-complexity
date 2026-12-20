"""Share the run helpers and the event observer of the system tests."""

from collections.abc import Callable, Collection, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pytest

from skcomplex.core.engine.problems import BaseProblem, Frame
from skcomplex.core.engine.runtime import BaseObserver, ConservationObserver, TrajectoryResult
from skcomplex.core.systems import BaseSystem
from skcomplex.core.types import Observable
from skcomplex.systems import all_systems

from ..conftest import _horizon


def _system_params(slow: Collection[str] = (), *, sample: bool = True) -> list[object]:
    """Return a test parameter per ready-made system, with the slow ones and the extras they need marked.

    A system is slow when it is named in `slow` or, with `sample`, when it is not the sampled system of its subfield,
    the first by name of those that need no extra, or of all when every one needs one, so a test over every system
    runs one system of each subfield by default, in the core install where the subfield has one, and the rest with
    `--slow`. A system is marked with the extras that it declares in `_extras`, which its tags name.
    """
    systems = all_systems()
    first: dict[str, str] = {}
    for name, system in sorted(systems, key=lambda pair: (bool(getattr(pair[1], '_extras', ())), pair[0])):
        first.setdefault(system.get_field(), name)
    sampled = set(first.values())
    params = []
    for name, system in systems:
        marks = [pytest.mark.extra(*extras)] if (extras := getattr(system, '_extras', ())) else []
        if name in slow or (sample and name not in sampled):
            marks.append(pytest.mark.slow)
        params.append(pytest.param(system, id=name, marks=marks))
    return params


def _configured(system: BaseSystem, **settings: object) -> BaseSystem:
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _drive(
    schedule: Mapping[str, Callable[[float], object]] | None,
    times: npt.NDArray[np.float64],
) -> dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None:
    """Return the drive data of functions of time evaluated at the frame times, or `None` without a schedule."""
    if not schedule:
        return None
    return {
        name: (times, np.asarray([function(time) for time in times], dtype=float))
        for name, function in schedule.items()
    }


def _simulate(
    system: BaseSystem,
    horizon: float | npt.NDArray[np.float64] | None = None,
    *,
    random_state: int | None = None,
    observables: Sequence[Observable] = (),
    **arguments: object,
) -> TrajectoryResult:
    """Return the trajectory of a system, with the seed and the observables it takes, prepared first if needed."""
    prepared = getattr(system, 'system_', None) is system and random_state is None and not observables
    configured = _configured(system, random_state=random_state, observables=observables)
    return (configured if prepared else configured.prepare()).simulate(horizon, **arguments)


def _run(system: BaseSystem, until: float, dt: float = 1, random_state: int = 0) -> TrajectoryResult:
    """Return the trajectory of a system run with a frame duration and a random state."""
    return _simulate(system, _horizon(until, dt), random_state=random_state)


def _observables(observed: BaseSystem | None) -> list[Observable]:
    """Return the standard observables of a ready-made system, or none without one."""
    return [] if observed is None else list(observed.observables)


def _run_monitored(system: BaseSystem, dt: float, until: float, observed: BaseSystem | None = None) -> TrajectoryResult:
    """Return the trajectory of a system under a conservation monitor, which raises on any leak.

    The observables are the standard observables of the ready-made system `observed`, or none without one.
    """
    observables = _observables(observed)
    return _simulate(system, _horizon(until, dt), observers=[ConservationObserver()], observables=observables)


def _peak(trajectory: TrajectoryResult, name: str) -> float:
    """Return the time at which a recorded series peaks."""
    return float(np.asarray(trajectory.times)[np.argmax(trajectory.get_values(name))])


def _series(system: BaseSystem, until: float) -> TrajectoryResult:
    """Return the trajectory of the composite of a ready-made system with frames at every step and its observables."""
    observables = _observables(system)
    return _simulate(system.prepare().system_, _horizon(until, 1), random_state=0, observables=observables)


def _run_seeded(system: BaseSystem, until: float, dt: float, observed: BaseSystem | None = None) -> TrajectoryResult:
    """Return the trajectory of a system run with a fixed random state.

    The observables are the standard observables of the ready-made system `observed`, or none without one.
    """
    return _simulate(system, _horizon(until, dt), random_state=0, observables=_observables(observed))


class EventsObserver(BaseObserver):
    """Observer that keeps the events of every frame and checks a condition on the frames."""

    def __init__(self, condition: Callable[[Frame], object] | None = None) -> None:
        self.condition = condition

    def _prepare(self, problem: BaseProblem) -> None:
        """Start with no events."""
        self.events_: list[object] = []
        self.passed_ = True

    def _apply(self, frame: Frame | None = None) -> None:
        """Keep the frame's events and check the condition."""
        if frame is None:
            return
        self.events_ += list(frame.events)
        if self.condition is not None:
            self.passed_ &= bool(self.condition(frame))
