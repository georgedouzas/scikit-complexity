"""Alternate transport and collision steps of a field."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import replace

import numpy as np
from sklearn.base import clone

from ..._tags import SolverTags, Tags
from ...components.laws import RateLaw
from ...errors import SolverError, ValidationError
from ...types import Array
from ..problems import Problem, RunState
from ..problems._steps import step_count
from ._runge_kutta import RungeKuttaSolver
from ._solver import Solver


class StrangSplittingSolver(Solver):
    """A solver that puts a full collision step between two half transport steps.

    Every step takes half a step of transport, a full step of collisions, and another half step of transport, which is
    of order 2. The transport solver moves the flux differences of the finite volume fields, such as a gas streaming
    along its positions, and the collision solver the source rates, such as its relaxation towards equilibrium, which
    the problem keeps apart. Choose it for kinetic equations with collisions, in models of rarefied gases, plasmas, and
    traffic.

    Read more in the user guide, under Solvers.

    Args:
        transport:
            The solver of the flux differences, or `None` for `RungeKuttaSolver`.

        collision:
            The solver of the source rates, or `None` for `RungeKuttaSolver`.

        dt:
            The largest internal time step, the length of one split step.

    Attributes:
        transport_:
            The prepared solver of the flux differences.

        collision_:
            The prepared solver of the source rates.

    See Also:
        SemiLagrangianSolver: Moves transport with any step.
        RungeKuttaSolver: Moves transport with shocks.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.components.laws.utils import coordinate, divergence, maximum_entropy
        >>> from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
        >>> from skcomplex.core.engine.solvers import StrangSplittingSolver
        >>> from skcomplex.core.systems import System
        >>> position = LatticeSpace(8, boundary='reflecting', discretization='finite-volume')
        >>> space = PhaseSpace(position, [('v', 16, -6.0, 6.0, False)])
        >>> gas = Element('gas', values={'x': np.repeat([1.0, 0.125], 64)}, space=space)
        >>> stream = Interaction('stream', roles={'target': 'gas'},
        ...     laws=lambda s: [RateLaw(s.target.x, -divergence([coordinate('v') * s.target.x, 0]))])
        >>> relax = Interaction('relax', roles={'target': 'gas'},
        ...     laws=lambda s: [RateLaw(s.target.x, maximum_entropy(s.target.x, axes=('v',)) - s.target.x)])
        >>> system = System(elements=[gas], interactions=[stream, relax], solver=StrangSplittingSolver(dt=0.005))
        >>> run = system.prepare().simulate([0.0, 0.1])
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
                law_forms=frozenset({'bilinear', 'rate'}),
                orders=frozenset({'integer'}),
                implicit=True,
            ),
        )

    def __init__(
        self,
        transport: Solver | None = None,
        collision: Solver | None = None,
        dt: float = 0.01,
    ) -> None:
        self.transport = transport
        self.collision = collision
        self.dt = dt

    def _get_flux_differences(self, t: float, x: Array, p: Array) -> Array:
        """Return the rates of the flux differences of the finite-volume fields."""
        rates = np.zeros(x.size)
        for volume in self.problem_.volumes:
            rates = rates + np.asarray(volume.apply(RunState(t, x, p)).values_, dtype=float)
        return rates

    def _check(self) -> None:
        """Raise an error for an inner solver that cannot advance rate laws or is invalid."""
        super()._check()
        for name, inner in {'transport': self.transport, 'collision': self.collision}.items():
            if inner is None:
                continue
            held = inner.get_tags().solver_tags
            if held is None or (held.law_forms and 'rate' not in held.law_forms):
                error_msg = (
                    f'The {name} of StrangSplittingSolver is {type(inner).__name__}, which does not advance '
                    f'{RateLaw._get_name()}. Give a solver of rate laws, such as RungeKuttaSolver.'
                )
                raise ValidationError(error_msg)
            inner._check()

    def _get_inner(self, solver: Solver | None, dt: float, problem: Problem) -> Solver:
        """Return an inner solver prepared on a part of the problem."""
        inner = RungeKuttaSolver(dt=dt) if solver is None else clone(solver)
        return inner.prepare(problem)

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the two inner solvers on the transport and the collision parts."""
        super()._prepare(context)
        problem = self.problem_
        if not problem.volumes or problem.sources is None:
            error_msg = 'StrangSplittingSolver splits flux differences from source rates, but the problem has no flux.'
            raise SolverError(error_msg)
        plain = replace(problem, accelerated=None, jacobian=None, sources=None)
        transport = replace(plain, drift=self._get_flux_differences)
        collision = replace(plain, drift=problem.sources, volumes=(), linear=())
        self.transport_ = self._get_inner(self.transport, self.dt / 2, transport)
        self.collision_ = self._get_inner(self.collision, self.dt, collision)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Advance from time `t` to time `until` in equal split steps no longer than `dt`.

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
        state = x
        for index in range(steps):
            time = t + index * h
            state = self.transport_._advance(time, state, p, time + h / 2)
            state = self.collision_._advance(time, state, p, time + h)
            state = self.transport_._advance(time + h / 2, state, p, time + h)
        return state
