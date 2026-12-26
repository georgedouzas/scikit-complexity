"""Share the fixtures of the tests of the visuals."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.spaces import BaseSpace
from skcomplex.engine.problems import AgentSnapshotResult, BaseProblem, Frame, Problem
from skcomplex.engine.runtime import BaseObserver, TrajectoryResult
from skcomplex.engine.viz import BaseVisual, RerunObserver
from skcomplex.systems import BaseSystem, System

N_INDIVIDUALS = 10


class Logs:
    """Recording stand-in that keeps the entity paths and archetypes it receives."""

    def __init__(self) -> None:
        self.logs: list[tuple[str, object]] = []
        self.static: list[str] = []

    def log(self, path: str, archetype: object, static: bool = False) -> None:
        """Keep a logged entity path and archetype, and whether it is static."""
        self.logs.append((path, archetype))
        if static:
            self.static.append(path)

    def of(self, path: str) -> list[object]:
        """Return the archetypes logged under a path."""
        return [archetype for logged, archetype in self.logs if logged == path]


def _stay(agent: SimpleNamespace, system: SimpleNamespace) -> None:
    """Leave an agent as it is."""


def _stay_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the rule that leaves every agent of the target as it is."""
    return [DynamicLaw(target=s.target, update=_stay)]


def _population() -> System:
    """Return a population without a space of individuals with a trait, whose rule leaves them as they are."""
    population = Element('population', values={'trait': np.zeros(N_INDIVIDUALS)}, n_members=N_INDIVIDUALS)
    return System(
        elements=[population],
        interactions=[Interaction('rule', roles={'target': 'population'}, laws=_stay_laws)],
    )


def _simulate(system: System | BaseSystem, **settings: object) -> TrajectoryResult:
    """Return the trajectory of a system."""
    return system.prepare().simulate(**settings)


def _frames(
    system: System | BaseSystem,
    steps: int,
    dt: float = 0.1,
) -> tuple[BaseProblem, list[Frame]]:
    """Return the problem and the frames of a run of a system."""
    frames = []

    class KeepObserver(BaseObserver):
        """Observer that keeps every frame."""

        def _apply(self, inputs: Frame | None) -> None:
            """Keep a frame."""
            if inputs is not None:
                frames.append(inputs)

    trajectory = _simulate(system, observers=[KeepObserver()], horizon=np.arange(0.0, steps * dt + dt / 2, dt))
    return trajectory.problem, frames


def _first_frame(system: System | BaseSystem) -> tuple[BaseProblem, Frame]:
    """Return the problem and the first frame of a system."""
    trajectory = _simulate(system, horizon=0.0)
    problem = trajectory.problem
    return problem, Frame(0, 0.0, trajectory.states[-1], trajectory.parameters[-1], problem)


def _radius(archetype: rr.Points2D | rr.Points3D) -> float:
    """Return the first radius of logged points."""
    radii = archetype.radii
    assert radii is not None
    return radii.as_arrow_array().to_pylist()[0]


def _problem_of(system: System | BaseSystem) -> BaseProblem:
    """Return the problem a system compiles to when it is prepared."""
    prepared = system.prepare()
    return prepared.system_._problem if isinstance(prepared, BaseSystem) else prepared._problem


def _prepared(system: System | BaseSystem | BaseProblem, **settings: object) -> RerunObserver:
    """Return a Rerun observer prepared on a system or a compiled problem."""
    problem = system if isinstance(system, BaseProblem) else _problem_of(system)
    return RerunObserver(**settings).prepare(problem)


def default_blueprint(system: System | BaseSystem | BaseProblem, **settings: object) -> rrb.Blueprint:
    """Return the default blueprint of a system or a compiled problem."""
    return _prepared(system, blueprint='default', **settings).blueprint_


def _views(blueprint: rrb.Blueprint) -> list[rrb.View]:
    """Return the views of a blueprint in layout order."""
    found: list[rrb.View] = []
    stack: list[rrb.Container | rrb.View] = [blueprint.root_container]
    while stack:
        part = stack.pop(0)
        if isinstance(part, rrb.View):
            found.append(part)
        else:
            stack = list(part.contents) + stack
    return found


@pytest.fixture(scope='module')
def log_agents() -> Callable[..., BaseVisual]:
    """Return a function that prepares a visual for agents in a space and logs one frame per snapshot."""
    problem = _problem_of(_population())
    assert isinstance(problem, Problem)

    def log(
        visual: BaseVisual,
        recording: rr.RecordingStream | None,
        path: str,
        snapshots: Sequence[AgentSnapshotResult],
        space: BaseSpace | None = None,
    ) -> BaseVisual:
        """Fit a visual to agents with the traits of the first snapshot, log every snapshot, and return the visual."""
        values = dict(snapshots[0].values)
        agents = replace(problem.agents[0], path=path, states=tuple(values), values=values)
        prepared = replace(problem, agent_space=space, agents=(agents,))
        visual.set_params(path=path, recording=recording).prepare(prepared)
        for step, snapshot in enumerate(snapshots):
            frame = Frame(
                step,
                float(step),
                prepared.initial_state,
                prepared.initial_parameters,
                prepared,
                {path: snapshot},
            )
            visual.apply(frame)
        return visual

    return log
