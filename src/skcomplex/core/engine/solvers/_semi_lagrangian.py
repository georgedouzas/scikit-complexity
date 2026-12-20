"""Advance fields whose fluxes are linear drifts."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np
import scipy.fft
from scipy.ndimage import map_coordinates

from ..._tags import SolverTags, Tags
from ...errors import SolverError
from ...types import Array
from ..problems import Problem
from ..problems._finite_volume_kernel import FiniteVolumeKernel
from ..problems._steps import step_count
from ._solver import Solver

SPLINE_ORDER = 3
SPLINE_MODES = {'zero-flux': 'nearest', 'fixed': 'constant'}


class SemiLagrangianSolver(Solver):
    """A solver of kinetic equations by the axis by axis shifts of Cheng and Knorr.

    It shifts every slice of a field along each axis in turn, such as the density of a gas along its positions and then
    its velocities. Every flux must be a drift `a u` whose speed `a` does not depend on the state. A shift along a
    periodic axis multiplies the Fourier modes of the slices, which keeps the total, and a shift along an interval reads
    a cubic spline, so a step may be longer than a cell takes to cross. Rate laws take one midpoint step between two
    half shifts. Choose it for transport in phase space, such as the electrons of a plasma, the bacteria of a swarm, and
    the stars of a galaxy.

    Read more in the user guide, under Solvers.

    Args:
        dt:
            The largest internal time step.

    See Also:
        StrangSplittingSolver: Splits transport and collisions.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.components.laws.utils import coordinate, divergence
        >>> from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
        >>> from skcomplex.core.engine.solvers import SemiLagrangianSolver
        >>> from skcomplex.core.systems import System
        >>> space = PhaseSpace(LatticeSpace(16, discretization='finite-volume'), [('v', 8, -6.0, 6.0, False)])
        >>> stream = Interaction('stream', roles={'target': 'gas'},
        ...     laws=lambda s: [RateLaw(s.target.x, -divergence([coordinate('v') * s.target.x, 0]))])
        >>> gas = Element('gas', values={'x': np.repeat([1.0, 0.5], 64)}, space=space)
        >>> solver = SemiLagrangianSolver(dt=0.5)
        >>> run = System(elements=[gas], interactions=[stream], solver=solver).prepare().simulate([0.0, 1.0])
        >>> round(float(run.get_values('gas.x')[-1].sum() / run.get_values('gas.x')[0].sum()), 4)
        1.0
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'ordinary differential equations',
                time=frozenset({'continuous'}),
                space=frozenset({'lattice', 'phase space'}),
                law_forms=frozenset({'rate'}),
                orders=frozenset({'integer'}),
                implicit=True,
            ),
        )

    def __init__(
        self,
        dt: float = 0.01,
    ) -> None:
        self.dt = dt

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the solver, raising a named error for a flux that is not a linear drift."""
        super()._prepare(context)
        problem = self.problem_
        if not problem.volumes:
            error_msg = 'SemiLagrangianSolver shifts along the drifts of flux laws, but the problem has none.'
            raise SolverError(error_msg)
        for volume in problem.volumes:
            if volume.volumes is not None:
                error_msg = (
                    f'SemiLagrangianSolver shifts whole slices, but {volume.owner} lives on a domain with partial '
                    'cells, such as a simplex. Use RungeKuttaSolver.'
                )
                raise SolverError(error_msg)
            if not volume.drifts:
                error_msg = (
                    f'SemiLagrangianSolver shifts along linear drifts, but the flux of {volume.owner} is not a linear '
                    'drift, with a coefficient free of the state and constant along its own axis. Use '
                    "RungeKuttaSolver(method='ssprk')."
                )
                raise SolverError(error_msg)

    def _get_shifted_periodic(self, values: Array, displacement: Array, axis: int, spacing: float) -> Array:
        """Return slices of an axis shifted by a displacement per slice."""
        length = values.shape[axis]
        waves = 2 * np.pi * np.fft.rfftfreq(length, d=spacing)
        shape = [1] * values.ndim
        shape[axis] = -1
        slices = np.take(displacement, [0], axis=axis)
        modes = np.exp(-1j * waves.reshape(shape) * slices)
        if length % 2 == 0:
            modes = np.where(waves.reshape(shape) == waves[-1], np.cos(waves[-1] * slices), modes)
        return np.asarray(scipy.fft.irfft(scipy.fft.rfft(values, axis=axis) * modes, n=length, axis=axis))

    def _get_shifted_spline(self, values: Array, displacement: Array, axis: int, *, spacing: float, kind: str) -> Array:
        """Return slices of an axis shifted by a displacement per slice."""
        moved = np.moveaxis(values, axis, -1)
        steps = np.moveaxis(displacement, axis, -1)[..., 0] / spacing
        sites = np.arange(moved.shape[-1], dtype=float)
        result = np.empty(moved.shape)
        for index in np.ndindex(moved.shape[:-1]):
            result[index] = map_coordinates(
                moved[index],
                [sites - steps[index]],
                order=SPLINE_ORDER,
                mode=SPLINE_MODES[kind],
            )
        return np.moveaxis(result, -1, axis)

    def _get_shifted_state(
        self,
        volume: FiniteVolumeKernel,
        x: Array,
        p: Array,
        *,
        t: float,
        h: float,
        axis: int,
    ) -> Array:
        """Return the state vector after one field shifts along one axis."""
        result = x.copy()
        states = volume._get_states(x)
        drifts = volume.get_drift_of(axis, states, x, p, t)
        spacing = volume.spacings[axis]
        for start, values, drift, (given, _) in zip(volume.starts, states, drifts, volume.boundaries, strict=True):
            kind = volume._get_kind(axis, given)
            displacement = np.broadcast_to(drift, values.shape) * h
            if not np.any(displacement):
                continue
            if kind == 'periodic':
                shifted = self._get_shifted_periodic(values, displacement, axis, spacing)
            else:
                shifted = self._get_shifted_spline(values, displacement, axis, spacing=spacing, kind=kind)
            result[start : start + volume.size] = shifted.ravel()
        return result

    def _sweep(self, x: Array, p: Array, t: float, h: float) -> Array:
        """Return the state after a symmetric sweep over all the axes of all the fields."""
        state = x
        for volume in self.problem_.volumes:
            axes = range(len(volume.dimensions))
            *outer, inner = axes
            for axis in outer:
                state = self._get_shifted_state(volume, state, p, t=t, h=h / 2, axis=axis)
            state = self._get_shifted_state(volume, state, p, t=t, h=h, axis=inner)
            for axis in reversed(outer):
                state = self._get_shifted_state(volume, state, p, t=t + h / 2, h=h / 2, axis=axis)
        return state

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Advance from time `t` to time `until` in equal steps no longer than `dt`.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The time to advance to.

        Returns:
            state:
                The state vector at time `until`.
        """
        steps = step_count(t, until, self.dt)
        h = (until - t) / steps
        sources = self.problem_.sources
        state = x
        for index in range(steps):
            time = t + index * h
            if sources is None:
                state = self._sweep(state, p, time, h)
                continue
            state = self._sweep(state, p, time, h / 2)
            middle = state + h / 2 * np.asarray(sources(time + h / 2, state, p), dtype=float)
            state = state + h * np.asarray(sources(time + h / 2, middle, p), dtype=float)
            state = self._sweep(state, p, time + h / 2, h / 2)
        return state
