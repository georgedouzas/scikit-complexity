"""Invasion fronts of a population that grows logistically and diffuses."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np

from ....core.components.spaces import LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import ReactionDiffusionSystem
from ...general.dynamics.types import Equations


class FisherKPPSystem(ReactionDiffusionSystem):
    """The Fisher-KPP equation, whose step invades the empty line as a front.

    The front has the speed `2 sqrt(r D)`.

    The system has the density `line.u`.

    `simulate()` runs to time 40 in frames 1 apart by default.

    Args:
        length:
            The number of sites of the line.

        D:
            The diffusion coefficient.

        r:
            The growth rate.

        spacing:
            The distance between sites.

        front:
            The fraction of the line that starts occupied, on its left.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Fisher 1937
        - Kolmogorov, Petrovsky, and Piskunov 1937

    Examples:
        >>> from skcomplex.systems.biology.ecology import FisherKPPSystem
        >>> int(FisherKPPSystem(length=100, front=0.1).prepare().system_.elements[0].values['u'].sum())
        10
    """

    _horizon = np.arange(41.0)

    _topics = ('field', 'fronts', 'reaction-diffusion', 'pde')

    def __init__(
        self,
        *,
        length: int = 800,
        D: float = 1.0,
        r: float = 1.0,
        spacing: float = 0.25,
        front: float = 0.05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='line',
            label=label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.length = length
        self.D = D
        self.r = r
        self.spacing = spacing
        self.front = front

    def _get_space(self) -> LatticeSpace:
        """Return the line of the sites, with the zero-flux boundary of the density."""
        return LatticeSpace(self.length, spacing=self.spacing, boundary=self._get_boundaries())

    def _get_boundaries(self) -> dict[str, object]:
        """Return the zero-flux boundary of the density."""
        return {'u': 'zero-flux'}

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        u = (np.arange(self.length) < self.front * self.length).astype(float)
        return {
            'u': u,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'D': self.D,
            'r': self.r,
        }

    def _get_equations(self) -> Equations:
        """Return the logistic growth of the density."""
        return {'u': lambda s: s.r * s.target.u * (1 - s.target.u)}

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the diffusion coefficient of the density."""
        return {'u': lambda s: s.D}
