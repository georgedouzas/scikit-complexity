"""Share the private functions that compile a system and run it into a trajectory."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
from sklearn.base import clone

from ..._tags import Tags
from ...base import BaseConfig
from ...errors import ValidationError
from ...types import Observable
from ..backends import BaseBackend, NumpyBackend
from ..compile import BaseCompiler
from ..problems import BaseProblem
from ..problems._composite_system import CompositeSystem
from ..solvers import BaseSolver, MetropolisSolver
from ._base import BaseClock, BaseObserver
from ._simulations import Simulation
from ._trajectories import TrajectoryResult
from .types import Horizon


def _clone_setting[ConfigT: BaseConfig](setting: ConfigT | None) -> ConfigT | None:
    """Return an unfitted copy of a solver, a backend, or a compiler.

    A run thus never changes the one it was given.

    Args:
        setting:
            The solver, the backend, or the compiler, or `None`.

    Returns:
        copy:
            The copy, or `None`.
    """
    return None if setting is None else clone(setting)


def _prepare_runners(
    system: CompositeSystem,
    solver: BaseSolver | None,
    backend: BaseBackend | None,
) -> tuple[CompositeSystem, BaseSolver | None, BaseBackend | None, BaseCompiler | None]:
    """Return the composite of a system with copies of its runners.

    The runners are the solver, the backend, and the compiler the system needs. A solver left out comes from the
    composite, and a Metropolis solver with moves becomes the solver of the sweeps of members that carries them. The
    compile checks the tags of the solver and the backend against those its laws show, and without a solver the tags of
    the compiled system choose the default one.

    Args:
        system:
            The system.

        solver:
            The solver, or `None` for the solver of the composite or the default one.

        backend:
            The backend, or `None` for the default one.

    Returns:
        composite:
            The composite of the components of the system.

        solver:
            The copy of the solver, or `None` for the tags to choose it.

        backend:
            The copy of the backend, or `None`.

        compiler:
            The copy of the compiler, or `None` for the pass compiler.
    """
    stepper = _clone_setting(system.solver if solver is None else solver)
    if isinstance(stepper, MetropolisSolver) and stepper.moves:
        stepper = stepper._get_member_solver()
    runner = _clone_setting(backend)
    composite = system.prepare().system_
    form = Simulation._get_default_compiler(composite)
    return composite, stepper if isinstance(stepper, BaseSolver) else None, runner, form


def compile_problem(
    system: CompositeSystem,
    *,
    solver: BaseSolver | None = None,
    backend: BaseBackend | None = None,
    observables: Sequence[Observable] = (),
) -> tuple[BaseProblem, BaseSolver, Tags]:
    """Return the problem compiled from a system, its solver, and its learned tags.

    It turns the laws of a system into a problem once, such as the problem of the state `'population.x'` of a logistic
    growth, so the runs of `run_problem` that change only starting values, drive data, or seeds skip compiling. The
    systems and the analyses of the library compile through it, for an epidemic, a reaction, or a market alike.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The composite of the system.

        solver:
            The solver, or `None` for the solver of the composite or the default one.

        backend:
            The backend the problem is compiled for, such as `NumbaBackend()`, or `None` for the default one.

        observables:
            The observables compiled with the problem.

    Returns:
        problem:
            The compiled problem, with the initial values of the system.

        solver:
            The solver of the runs, which every run copies.

        tags:
            The tags of the system, with what its laws and its compiled form show.

    See Also:
        run_problem: Runs a system from the problem it returns.

    Examples:
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> system = LogisticGrowthSystem().prepare().system_
        >>> system.states_, type(system.solver_).__name__
        (('population.x',), 'ScipyODESolver')
    """
    composite, stepper, runner, form = _prepare_runners(system, solver, backend)
    simulation = Simulation(composite, compiler=form, solver=stepper, backend=runner, observables=observables).prepare()
    return simulation.problem_, simulation.stepper_, simulation.tags_


def run_problem(
    system: CompositeSystem,
    compiled: tuple[BaseProblem, BaseSolver] | None,
    *,
    horizon: Horizon | None,
    start_time: float = 0.0,
    initial_state: Mapping[str, object] | None = None,
    solver: BaseSolver | None = None,
    backend: BaseBackend | None = None,
    observables: Sequence[Observable] = (),
    observers: Sequence[BaseObserver] = (),
    invariants: Mapping[str, float] | None = None,
    drive: Mapping[str, tuple[npt.ArrayLike, npt.ArrayLike]] | None = None,
    random_state: int | np.random.Generator | None = None,
    checked: bool = False,
    clock: BaseClock | None = None,
    record_draws: bool = False,
    replay: TrajectoryResult | None = None,
) -> TrajectoryResult:
    """Return the trajectory of a run of a system, from its compiled problem if given.

    It runs a system from its start time through the frame times of `horizon`, from the problem that `compile_problem`
    built when one is given, so runs that change only starting values, such as `{'population.x': 2.0}`, skip compiling.
    `BaseSystem.simulate` and the experiments run through it, for an epidemic, a reaction, or a market alike.

    Read more in the user guide, under Run experiments.

    Args:
        system:
            The composite of the system.

        compiled:
            The problem compiled from the system with the solver of its runs, or `None` to compile the system.

        horizon:
            The end time of the run, with frames at the default spacing of the form, or the array of frame times.

        start_time:
            The time of the first frame.

        initial_state:
            Initial values by dotted state name, or `None` for those of the problem.

        solver:
            The solver, or `None` for the one of the compiled problem, of the composite, or the default one.

        backend:
            The backend, or `None` for the default one.

        observables:
            The observables of a system that is compiled for the run.

        observers:
            The observers that receive every frame.

        invariants:
            The tolerance of every observable that must stay constant, or `None` for none.

        drive:
            The data times and values per dotted parameter name, or `None` for none.

        random_state:
            The seed or the generator of the random numbers of the run.

        checked:
            Whether to check after every frame that every state lies in its domain.

        clock:
            The clock that paces frames against wall time, or `None` to run as fast as possible.

        record_draws:
            Whether to record the named draws and jump firings of the run.

        replay:
            A trajectory recorded with its draws, whose draws the run forces, or `None`.

    Returns:
        trajectory:
            The trajectory of the system from the start time through the horizon.

    Raises:
        ValidationError:
            The system is not a system, or no horizon is given.

    See Also:
        compile_problem: Compiles the problem it starts from.

    Examples:
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> system = LogisticGrowthSystem().prepare({'population.x': 2.0})
        >>> system.simulate(horizon=[1.0, 2.0]).times.tolist()
        [0.0, 1.0, 2.0]
    """
    if not isinstance(system, CompositeSystem):
        error_msg = f'simulate takes a system, not {system!r}.'
        raise ValidationError(error_msg)
    if horizon is None:
        error_msg = f'The system {system.label!r} has no horizon. Pass one, such as `simulate(horizon=10)`.'
        raise ValidationError(error_msg)
    if (record_draws or replay is not None) and backend is None:
        backend = NumpyBackend()
    source: CompositeSystem | BaseProblem
    if compiled is None:
        source, stepper, runner, form = _prepare_runners(system, solver, backend)
    else:
        source, runner, form, observables = compiled[0], _clone_setting(backend), None, ()
        stepper = compiled[1] if solver is None else solver
    simulation = Simulation(
        source,
        compiler=form,
        solver=stepper,
        backend=runner,
        observers=observers,
        drive=drive,
        observables=observables,
        invariants=invariants,
        initial_state=initial_state,
        random_state=random_state,
        checked=checked,
        clock=clock,
        times=horizon,
        start_time=start_time,
        record_draws=record_draws,
        replay=replay,
    )
    trajectory: TrajectoryResult = simulation.prepare().apply().trajectory_
    return trajectory
