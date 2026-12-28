"""Test the `_matrices` module of `skcomplex.engine.viz`."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
import xarray as xr
from sage.all__sagemath_symbolics import exp

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.runtime import RecorderObserver
from skcomplex.engine.solvers import GradientDescentSolver
from skcomplex.engine.viz import MatrixVisual, RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, check_random_state

TRAINED = ('input.D', 'recurrence.A', 'readout.W', 'hidden.b', 'outputs.c')
N_HIDDEN = 4
WINDOW = 12
WEIGHT_SCALE = 0.5


def _input_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the drive of the hidden units, the inputs weighted by `D`, in the phase `drive`."""
    return [
        DynamicLaw(
            target=s.get_value('hidden.u'),
            update=reduction(s.get_value('inputs.x'), weights=s.get_value('D')),
            label='drive',
        ),
    ]


def _recurrence_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next activity of the hidden units, a sigmoid of their recurrent input, in the phase `hidden`."""
    hidden = s.get_value('hidden')
    activity = 1 / (1 + exp(-(reduction(hidden.s, weights=s.get_value('A')) + hidden.u + hidden.b)))
    return [DynamicLaw(target=hidden.s, update=activity, label='hidden')]


def _readout_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next prediction of the outputs, a sigmoid of the weighted activities, in the phase `readout`."""
    prediction = 1 / (
        1 + exp(-(reduction(s.get_value('hidden.s'), weights=s.get_value('W')) + s.get_value('outputs.c')))
    )
    return [DynamicLaw(target=s.get_value('outputs.y'), update=prediction, label='readout')]


def _squared_error(member: SimpleNamespace) -> object:
    """Return the squared error of the prediction of an output unit."""
    return (member.y - member.target) ** 2


def _temporal_xor(n_bits: int, rng: np.random.Generator) -> xr.Dataset:
    """Return windows of a stream whose every third bit is the exclusive or of the two before, with the next bits."""
    bits = rng.integers(0, 2, n_bits).astype(float)
    triples = n_bits // 3
    bits[2 : 3 * triples : 3] = np.logical_xor(bits[0 : 3 * triples : 3], bits[1 : 3 * triples : 3])
    starts = np.arange(0, len(bits) - WINDOW, 3)
    inputs = np.stack([bits[start : start + WINDOW] for start in starts])
    targets = np.stack([bits[start + 1 : start + WINDOW + 1] for start in starts])
    xor = np.broadcast_to(np.arange(WINDOW) % 3 == 1, inputs.shape).astype(float)
    return xr.Dataset(
        {
            'net.inputs.x': (('sample', 'step', 'member'), inputs[..., np.newaxis]),
            'net.outputs.target': (('sample', 'step', 'member'), targets[..., np.newaxis]),
            'solver/xor_error': (('sample', 'step'), xor),
            'solver/random_error': (('sample', 'step'), 1.0 - xor),
        },
    )


def _elman(n_bits: int, random_state: int | None = None) -> System:
    """Return a prepared Elman network that trains on a temporal XOR stream."""
    rng = check_random_state(random_state)
    data = _temporal_xor(n_bits, rng)
    net = System(
        'net',
        components=[
            Element('inputs', values={'x': 0.0}, n_members=1),
            Element('hidden', values={'s': 0.5, 'u': 0.0, 'b': 0.0}, n_members=N_HIDDEN),
            Element('outputs', values={'y': 0.5, 'c': 0.0, 'target': 0.0}, n_members=1),
            Interaction(
                'input',
                roles={'target': 'hidden', 'source': 'inputs'},
                constants={'D': rng.normal(0.0, WEIGHT_SCALE, (N_HIDDEN, 1))},
                laws=_input_laws,
            ),
            Interaction(
                'recurrence',
                roles={'target': 'hidden'},
                constants={'A': rng.normal(0.0, WEIGHT_SCALE, (N_HIDDEN, N_HIDDEN))},
                laws=_recurrence_laws,
            ),
            Interaction(
                'readout',
                roles={'target': 'outputs', 'source': 'hidden'},
                constants={'W': rng.normal(0.0, WEIGHT_SCALE, (1, N_HIDDEN))},
                laws=_readout_laws,
            ),
        ],
    )
    solver = GradientDescentSolver(
        system='net',
        trained=TRAINED,
        loss=Observable('error', group='outputs', kind='sum', expression=_squared_error),
        optimizer_params={'learning_rate': 0.05},
        batch_size=16,
        metrics=(
            Observable('xor_error', group='outputs', kind='sum', expression=_squared_error),
            Observable('random_error', group='outputs', kind='sum', expression=_squared_error),
        ),
    )
    return System(components=[net], solver=solver, random_state=random_state).prepare(data)


def _views(blueprint):
    """Return the views of a blueprint in layout order."""
    found, stack = [], [blueprint.root_container]
    while stack:
        part = stack.pop(0)
        if isinstance(part, rrb.View):
            found.append(part)
        else:
            stack = list(part.contents) + stack
    return found


@pytest.mark.extra('learning')
def test_matrix_visual_logs_the_recurrent_weights(tmp_path: Path) -> None:
    """Test that the recurrent weights are a 4 by 4 image at every frame whose values change while training."""
    recorder = RecorderObserver()
    observer = RerunObserver('test', save_path=tmp_path / 'run.rrd')
    trajectory = _elman(30, random_state=0).simulate(observers=[observer, recorder], horizon=3)
    visual = next(item for item in observer.visuals_ if isinstance(item, MatrixVisual) and item.variable == 'A')
    assert (visual.name_, visual.shape_) == ('net/recurrence.A', (4, 4))
    values = trajectory.get_values('net/recurrence.A')
    assert not np.array_equal(values[0], values[-1])
    assert observer.logged_frames_ == 4


@pytest.mark.extra('learning')
def test_matrix_visual_rejects_a_variable_that_is_not_a_matrix() -> None:
    """Test that a variable without two dimensions raises an error."""
    problem = _elman(30).simulate(horizon=0).problem
    with pytest.raises(ValidationError, match='no matrix'):
        MatrixVisual('b', path='net/hidden', recording=rr.RecordingStream('test')).prepare(problem)


@pytest.mark.extra('learning')
def test_first_view_of_a_system_that_trains() -> None:
    """Test that the first view of a system that trains is the time series of its loss and metrics over epochs."""
    observer = RerunObserver(blueprint='default').prepare(
        _elman(30).simulate(horizon=0).problem,
    )
    first = _views(observer.blueprint_)[0]
    assert isinstance(first, rrb.TimeSeriesView)
    assert str(first.origin) == '/reporters/solver'


@pytest.mark.extra('learning')
def test_default_blueprint_of_a_system_that_trains() -> None:
    """Test that the default blueprint holds the loss and one heat map per trained matrix, and no inner state."""
    observer = RerunObserver(blueprint='default').prepare(
        _elman(30).simulate(horizon=0).problem,
    )
    origins = [str(view.origin) for view in _views(observer.blueprint_)]
    assert origins == ['/reporters/solver', 'net/input/D', 'net/recurrence/A', 'net/readout/W']
