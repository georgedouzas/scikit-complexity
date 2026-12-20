"""The checks every gallery script runs on the systems it defines."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import re
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.base import clone

from skcomplex.core.engine.problems import Problem
from skcomplex.core.engine.runtime import BaseObserver, TrajectoryResult
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem

FRAMES = 10
SPACING = 0.05
PROBED_COLUMNS = 40
PROBED_STATES = 3


def _run_briefly(
    system: BaseSystem,
    folder: Path,
    observers: Sequence[BaseObserver],
) -> tuple[TrajectoryResult, RerunObserver]:
    """Return a run of a few frames and its Rerun observer, in whole steps where the form takes only those."""
    for spacing in (SPACING, 1.0):
        rerun = RerunObserver(system.label, save_path=folder / 'run.rrd')
        try:
            trajectory = system.simulate(
                np.arange(FRAMES + 1) * spacing,
                observers=[rerun, *(clone(observer) for observer in observers)],
            )
        except ValidationError as error:
            if 'not a whole step' not in str(error):
                raise
            continue
        return trajectory, rerun
    error_msg = f'The system {system.label!r} runs neither {SPACING} apart nor in whole steps.'
    raise AssertionError(error_msg)


def _get_undeclared_laws(compiled: object) -> list[str]:
    """Return the laws an interaction returned that its class does not list, through the system tree."""
    found = [
        f'{interaction.label}: {type(law).__name__}'
        for interaction in getattr(compiled, 'interactions', ())
        for law in getattr(interaction, 'laws_', ())
        if interaction.get_requirements().laws and not isinstance(law, interaction.get_requirements().laws)
    ]
    return found + [item for child in getattr(compiled, 'systems', ()) for item in _get_undeclared_laws(child)]


def _check_values(trajectory: TrajectoryResult, rerun: RerunObserver) -> None:
    """Check that every state and observable has a value at every frame, and that Rerun logged every frame."""
    problem = trajectory.problem
    frames = len(trajectory.times)
    assert rerun.logged_frames_ == frames, f'Rerun logged {rerun.logged_frames_} of {frames} frames.'
    for name in problem.states.names:
        assert len(trajectory.get_values(name)) == frames, name
    for scope, observable in problem.observables:
        name = f'{scope}/{observable.label}' if scope else observable.label
        assert len(trajectory.get_values(name)) == frames, name


def _check_jacobian(system: BaseSystem) -> None:
    """Check that the Jacobian pattern of an ODE form holds the central differences of its drift at random states."""
    problem = system.system_._problem
    if not isinstance(problem, Problem) or problem.jacobian is None or problem.delays or problem.drift is None:
        return
    pattern = problem.jacobian.get_pattern()
    if pattern is None:
        return
    pattern = pattern.tocsc()
    rng = np.random.default_rng(0)
    parameters = problem.initial_parameters
    for _ in range(PROBED_STATES):
        x = problem.initial_state * (1 + 0.1 * rng.random(problem.initial_state.size)) + 0.01 * rng.random(
            problem.initial_state.size,
        )
        rates = np.abs(problem.drift(0.0, x, parameters))
        for column in rng.choice(x.size, min(x.size, PROBED_COLUMNS), replace=False):
            step = 1e-6 * max(1.0, abs(x[column]))
            shift = np.zeros(x.size)
            shift[column] = step
            with np.errstate(all='ignore'):
                derivative = (problem.drift(0.0, x + shift, parameters) - problem.drift(0.0, x - shift, parameters)) / (
                    2 * step
                )
            found = set(np.flatnonzero(np.isfinite(derivative) & (np.abs(derivative) > 1e-8 + 1e-7 * rates)))
            allowed = set(pattern[:, [column]].nonzero()[0])
            assert found <= allowed, f'Column {column} of the Jacobian reaches rows {sorted(found - allowed)}.'


def _check_seeded(system: BaseSystem, built: BaseSystem) -> None:
    """Check that two runs of a stochastic system with the same seed repeat.

    The randomness is read from the prepared system, which knows what the laws of its interactions draw.
    """
    randomness = built.get_tags().system_tags.randomness
    if randomness != 'stochastic':
        return
    horizon = np.arange(FRAMES + 1) * SPACING
    runs = []
    for _ in range(2):
        seeded = clone(system).set_params(random_state=0).prepare()
        try:
            runs.append(seeded.simulate(horizon).states)
        except ValidationError as error:
            if 'not a whole step' not in str(error):
                raise
            runs.append(seeded.simulate(np.arange(FRAMES + 1) * 1.0).states)
    np.testing.assert_array_equal(runs[0], runs[1], err_msg='Two runs with the same seed differ.')


def check_system(system: BaseSystem, *, observers: Sequence[BaseObserver] = ()) -> None:
    """Check that a system of a gallery script works as every system of the library must.

    It builds, validates, and compiles the system, simulates a few frames with the default `RerunObserver` and the
    observers of the script, checks that every state and observable has a value at every frame, that the interactions
    return only the laws their classes list, and that a clone runs alike. It checks that the Jacobian pattern of an
    ODE form holds finite differences, and that two seeded runs of a stochastic system repeat. The system itself is
    left as it is: the checks run on clones.

    Args:
        system:
            The system the script defines.

        observers:
            The observers the script defines beside the default `RerunObserver`. Each runs on a clone, so an observer
            that raises fails the check.

    Raises:
        AssertionError:
            A check failed, named in the message.
    """
    built = clone(system).set_params(random_state=0).prepare()
    assert _get_undeclared_laws(built.system_._composite) == [], 'An interaction returns laws its class does not list.'
    with tempfile.TemporaryDirectory() as folder:
        trajectory, rerun = _run_briefly(built, Path(folder), observers)
    _check_values(trajectory, rerun)
    names = trajectory.problem.states.names
    assert clone(system).prepare().simulate(0).problem.states.names == names, 'A clone compiles other states.'
    _check_jacobian(built)
    _check_seeded(system, built)


@contextmanager
def expect_error(error: type[BaseException], match: str = '') -> Iterator[None]:
    """Check that the block raises an error of a type whose message matches a pattern.

    It is the check of `pytest.raises` for the gallery scripts, which run without pytest.

    Args:
        error:
            The type of the error the block must raise.

        match:
            A regular expression that the message must match, by `re.search`.

    Raises:
        AssertionError:
            The block raised nothing, or a message that does not match.
    """
    message = None
    try:
        yield
    except error as raised:
        message = str(raised)
    if message is None:
        error_msg = f'The block raised no {error.__name__}.'
        raise AssertionError(error_msg)
    if not re.search(match, message):
        error_msg = f'The message {message!r} does not match {match!r}.'
        raise AssertionError(error_msg)
