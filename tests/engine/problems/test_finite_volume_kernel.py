"""Test the `FiniteVolumeKernel` class."""

import dataclasses
import math
import time
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.stats import irwinhall

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence
from skcomplex.components.spaces import BaseSpace, LatticeSpace, PhaseSpace
from skcomplex.engine.solvers import RungeKuttaSolver
from skcomplex.errors import SolverError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Step

from ...conftest import _horizon

N_STATES = 5
DAM_SPEED_UP = 15.0
FINITE_VOLUME_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


class SimplexSpace(PhaseSpace):
    """Phase space whose class axes are frequencies summing to at most one, with partial cells on the slanted face."""

    def _prepare(self, context: None = None) -> None:
        """Set the fraction of every cell and face inside the simplex."""
        super()._prepare(context)
        dimensions, cells = len(self.axes), int(self.axes[0][1])
        positions = (1,) * len(self.position_axes_)
        indices = np.indices((cells,) * dimensions).sum(axis=0)
        self.volumes_ = np.reshape(self._get_fraction(cells - indices, dimensions), (*positions, *indices.shape))
        apertures = [np.ones((1,) * self.n_dim_) for _ in self.position_axes_]
        for axis in range(dimensions):
            faces = [cells] * dimensions
            faces[axis] = cells + 1
            grid = np.indices(faces)
            fraction = self._get_fraction(cells - grid.sum(axis=0), dimensions - 1)
            apertures.append(np.reshape(fraction, (*positions, *fraction.shape)))
        self.apertures_ = tuple(apertures)

    def _get_volumes(self) -> npt.NDArray[np.float64]:
        """Return the fraction of the volume of every cell inside the simplex."""
        return self.volumes_

    def _get_apertures(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the fraction of every face inside the simplex along every axis."""
        return self.apertures_

    @staticmethod
    def _get_fraction(room: npt.NDArray[np.int_], dimensions: int) -> npt.NDArray[np.float64]:
        """Return the fraction of a unit cube of a dimension whose coordinates sum to at most the room."""
        if dimensions == 0:
            return (room > 0).astype(float)
        return np.asarray(irwinhall(dimensions).cdf(room), dtype=float)


def _shallow_water(n_cells, solver=FINITE_VOLUME_SOLVER):
    """Return the dam break of still water at depths 2 and 1 on a channel of length 10, with open edges."""
    depth = np.where(np.arange(n_cells) < n_cells // 2, 2.0, 1.0)
    space = LatticeSpace(
        n_cells,
        spacing=10.0 / n_cells,
        boundary={'h': 'zero-flux', 'q': 'zero-flux'},
        discretization='finite-volume',
    )
    channel = Element('channel', values={'h': depth, 'q': np.zeros(n_cells)}, space=space)
    mass = Interaction(
        'mass',
        roles={'target': 'channel'},
        laws=lambda s: [DynamicLaw(target=s.get_value('channel.h'), rate=-divergence([s.get_value('channel.q')]))],
    )
    momentum = Interaction(
        'momentum',
        roles={'target': 'channel'},
        constants={'g': 9.81},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('channel.q'),
                rate=-divergence(
                    [
                        s.get_value('channel.q') ** 2 / s.get_value('channel.h')
                        + s.get_value('g') * s.get_value('channel.h') ** 2 / 2,
                    ],
                ),
            ),
        ],
    )
    return System(components=[channel, mass, momentum], solver=solver)


def _burgers(n_cells):
    """Return the Burgers sine `1.5 + sin(x)` on a periodic line of length `2 pi`, which steepens into a shock."""
    spacing = 2 * math.pi / n_cells
    centers = (np.arange(n_cells) + 0.5) * spacing
    space = LatticeSpace(n_cells, spacing=spacing, discretization='finite-volume')
    line = Element('line', values={'u': 1.5 + np.sin(centers)}, space=space)
    transport = Interaction(
        'transport',
        roles={'target': 'line'},
        laws=lambda s: [DynamicLaw(target=s.get_value('line.u'), rate=-divergence([s.get_value('line.u') ** 2 / 2]))],
    )
    return System(components=[line, transport], solver=FINITE_VOLUME_SOLVER)


def _cyclic_laws(s):
    """Return one conservation law per state, the Burgers flux plus the next state, with no closed-form eigenvalues."""
    states = [getattr(s.get_value('line'), f'u{index}') for index in range(N_STATES)]
    return [
        DynamicLaw(target=state, rate=-divergence([state**2 / 2 + states[(index + 1) % N_STATES] / 2]))
        for index, state in enumerate(states)
    ]


def _volume(system):
    """Return the compiled problem and the finite-volume kernel of the only field of a system."""
    problem = system.prepare().system_._problem
    return problem, problem.volumes[0]


def test_max_speed_matches_numerical_eigenvalues():
    """Test that the closed-form speeds of the dam break agree with the numerical eigenvalues."""
    problem, volume = _volume(_shallow_water(200))
    rng = np.random.default_rng(0)
    depth, discharge = volume.starts
    x = problem.initial_state.copy()
    x[depth : depth + 200] = rng.uniform(0.5, 2.0, 200)
    x[discharge : discharge + 200] = rng.uniform(-1.0, 1.0, 200)
    closed = volume.get_max_speed(x, problem.initial_constants)
    assert volume.speeds
    numerical = volume.set_params(speeds=()).get_max_speed(x, problem.initial_constants)
    assert not volume.speeds
    assert closed == pytest.approx(numerical, rel=1e-12)


def _timed_dam_break(closed):
    """Return the time and the final state of the dam break on 1600 cells, with closed-form or numerical speeds."""
    problem = _shallow_water(1600, RungeKuttaSolver(method='ssprk', dt=0.01)).prepare().system_._problem
    if not closed:
        problem.volumes[0].set_params(speeds=())
    solver = RungeKuttaSolver(method='ssprk', dt=0.01).prepare(dataclasses.replace(problem, until=0.5))
    step = Step(0.0, solver.initial_state_.copy(), problem.initial_constants.copy(), 0.5)
    start = time.perf_counter()
    state = solver.apply(step, final=True).state_
    return time.perf_counter() - start, state


@pytest.mark.benchmark
def test_run_is_faster_with_closed_form_speeds():
    """Test that closed-form speeds run the dam break faster than numerical eigenvalues with the same solution."""
    _timed_dam_break(True)
    fast, closed = _timed_dam_break(True)
    slow, numerical = _timed_dam_break(False)
    assert slow / fast >= DAM_SPEED_UP
    np.testing.assert_allclose(closed, numerical, rtol=0, atol=1e-10)


@pytest.mark.slow
def test_run_keeps_burgers_shock_conservative_and_monotone():
    """Test that the Burgers shock keeps its total and forms no new extrema with the closed-form speeds."""
    system = _burgers(400).prepare()
    initial = np.asarray(system.system_.elements[0].values['u'])
    _, volume = _volume(system)
    values = system.simulate(horizon=_horizon(2, 2)).states[-1]
    assert volume.speeds
    assert values.sum() == pytest.approx(initial.sum(), rel=1e-12)
    assert initial.min() - 1e-12 <= values.min() <= values.max() <= initial.max() + 1e-12


@pytest.mark.slow
def test_run_falls_back_to_numerical_eigenvalues_without_closed_form():
    """Test that a Jacobian without closed-form eigenvalues uses numerical ones and conserves the totals."""
    n = 40
    centers = (np.arange(n) + 0.5) * 2 * math.pi / n
    values = {f'u{index}': 1.0 + 0.2 * np.sin(centers + index) for index in range(N_STATES)}
    space = LatticeSpace(n, spacing=2 * math.pi / n, discretization='finite-volume')
    field = Element('line', values=values, space=space)
    flux = Interaction('flux', roles={'target': 'line'}, laws=_cyclic_laws)
    system = System(components=[field, flux], solver=RungeKuttaSolver(method='ssprk', dt=0.01))
    _, volume = _volume(system)
    trajectory = system.simulate(horizon=_horizon(0.5, 0.5))
    assert not volume.speeds
    for index in range(N_STATES):
        total = values[f'u{index}'].sum()
        assert trajectory.get_values(f'line.u{index}')[-1].sum() == pytest.approx(total, rel=1e-12)


def test_max_speed_rejects_states_outside_the_hyperbolic_region():
    """Test that non-real closed-form speeds raise a solver error naming the field."""
    problem, volume = _volume(_shallow_water(20))
    x = problem.initial_state.copy()
    x[volume.starts[0] : volume.starts[0] + 20] = -1.0
    with pytest.raises(SolverError, match='channel'):
        volume.get_max_speed(x, problem.initial_constants)


@pytest.mark.parametrize('space_type', [PhaseSpace, SimplexSpace])
def test_max_speed_divides_by_the_smallest_cell_volume(space_type):
    """Test that the wave speed of a field on a simplex is doubled by its half cells, and kept on a phase space."""
    position = LatticeSpace((1,), discretization='finite-volume')
    space = space_type(position, [('x', 8, 0.0, 1.0, False), ('y', 8, 0.0, 1.0, False)])
    groups = AmountElement('groups', space=space)
    flow = Interaction(
        'flow',
        roles={'target': 'groups'},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('groups.x'),
                rate=-divergence([0, 0.5 * s.get_value('groups.x'), -0.25 * s.get_value('groups.x')]),
            ),
        ],
    )
    problem, volume = _volume(System(components=[groups, flow]))
    speed = volume.get_max_speed(problem.initial_state, problem.initial_constants)
    assert speed == pytest.approx(1.0 if space_type is SimplexSpace else 0.5)
