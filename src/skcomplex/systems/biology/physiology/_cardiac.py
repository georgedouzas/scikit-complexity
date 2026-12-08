"""Physiology systems: electrical waves in cardiac tissue and excitable media."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import laplacian
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, Role
from ...general.dynamics import ReactionDiffusionSystem
from ...general.dynamics.types import Equations

ALIEV_PANFILOV_SOLVER = RungeKuttaSolver(dt=0.05)
BARKLEY_SOLVER = RungeKuttaSolver(dt=0.2)


class AlievPanfilovElement(Element):
    """Cardiac tissue of Aliev and Panfilov, with its potential and recovery.

    Args:
        label:
            The label of the tissue.

        u:
            The initial potential.

        v:
            The initial recovery.

        space:
            The space whose sites hold one member each, or `None` for one member.

    Examples:
        >>> from skcomplex.systems.biology.physiology import AlievPanfilovElement
        >>> AlievPanfilovElement('tissue', u=1.0).u
        1.0
    """

    def __init__(
        self,
        label: str,
        *,
        u: float | Array = 0.0,
        v: float | Array = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.u = u
        self.v = v


class AlievPanfilovInteraction(Interaction):
    """Excitation and recovery of cardiac tissue of Aliev and Panfilov, an excitable medium.

    The potential follows `u' = -k u (u - a) (u - 1) - u v` and the recovery `v' = (epsilon0 + mu1 v / (u + mu2))
    (-v - k u (u - a - 1))`, and a diffusion of the potential couples the cells of the tissue. The recovery rate
    depends on the state, so the action potential lasts longer than in the FitzHugh-Nagumo medium and its duration
    adapts to the pacing rate.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the tissue, whose values are `u`, `v`, `k`, `a`, `epsilon0`, `mu1`, and `mu2`.

        k:
            The strength of the excitation.

        a:
            The excitation threshold.

        epsilon0:
            The recovery rate far from the excited state.

        mu1:
            The growth of the recovery rate with the recovery.

        mu2:
            The offset of the recovery rate.

    Examples:
        >>> from skcomplex.systems.biology.physiology import AlievPanfilovInteraction
        >>> AlievPanfilovInteraction('kinetics', target='tissue').target
        'tissue'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float | Array, RealSet.open(0, oo)] = 8.0,
        a: Annotated[float | Array, RealSet.open(0, oo)] = 0.15,
        epsilon0: Annotated[float | Array, RealSet.open(0, oo)] = 0.002,
        mu1: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.2,
        mu2: Annotated[float | Array, RealSet.open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.a = a
        self.epsilon0 = epsilon0
        self.mu1 = mu1
        self.mu2 = mu2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the excited potential and its state-dependent recovery.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        recovery_rate = context.epsilon0 + context.mu1 * s.v / (s.u + context.mu2)
        self.laws_ = [
            RateLaw(s.u, -context.k * s.u * (s.u - context.a) * (s.u - 1) - s.u * s.v),
            RateLaw(s.v, recovery_rate * (-s.v - context.k * s.u * (s.u - context.a - 1))),
        ]


class AlievPanfilovSystem(BaseSystem):
    """The Aliev-Panfilov system of cardiac tissue, started from a broken wave.

    The broken wave curls into a spiral.

    A spiral wave in heart muscle is a re-entrant arrhythmia, a tachycardia, and its breakup into many waves systems
    fibrillation. The upper half of the tissue starts excited and its left half refractory, so the free end of the wave
    rotates. The system has the potential `tissue.u` and the recovery `tissue.v`.

    `simulate()` runs to time 200 in frames 2 apart by default.

    Args:
        shape:
            The number of rows and columns of the lattice with zero-flux edges.

        D:
            The diffusion of the potential.

        k:
            The strength of the excitation.

        a:
            The excitation threshold.

        epsilon0:
            The recovery rate far from the excited state.

        mu1:
            The growth of the recovery rate with the recovery.

        mu2:
            The offset of the recovery rate.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Aliev and Panfilov 1996
        - Datseris and Parlitz 2022

    Examples:
        >>> from skcomplex.systems.biology.physiology import AlievPanfilovSystem
        >>> AlievPanfilovSystem(shape=(20, 20)).prepare().system_.interactions[0].k
        8.0
    """

    _horizon = np.arange(101) * 2.0

    _topics = ('field', 'excitable media', 'spirals', 'cardiac', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        D: float = 1.0,
        k: float = 8.0,
        a: float = 0.15,
        epsilon0: float = 0.002,
        mu1: float = 0.2,
        mu2: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ALIEV_PANFILOV_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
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
        self.shape = shape
        self.D = D
        self.k = k
        self.a = a
        self.epsilon0 = epsilon0
        self.mu1 = mu1
        self.mu2 = mu2

    def _build_system(self) -> System:
        """Return the system of the Aliev-Panfilov system of cardiac tissue."""
        rows, columns = self.shape
        u, v = np.zeros(self.shape), np.zeros(self.shape)
        u[: rows // 2, :] = 1.0
        v[:, : columns // 2] = 2.0
        space = LatticeSpace((rows, columns), boundary='reflecting')
        tissue = AlievPanfilovElement(
            'tissue',
            u=u,
            v=v,
            space=space,
        )
        diffusion = Interaction(
            'diffusion',
            roles={'target': 'tissue'},
            laws=lambda s: [RateLaw(s.target.u, self.D * laplacian(s.target.u))],
        )
        kinetics = AlievPanfilovInteraction(
            'kinetics',
            target='tissue',
            k=self.k,
            a=self.a,
            epsilon0=self.epsilon0,
            mu1=self.mu1,
            mu2=self.mu2,
        )
        return System(
            self.label,
            elements=[tissue],
            interactions=[kinetics, diffusion],
        )


class BarkleySystem(ReactionDiffusionSystem):
    """Barkley's excitable medium, started from orthogonal stripes.

    The crossing of the stripes curls into a spiral wave.

    The excitation `u` and the recovery `w` start as orthogonal stripes of zeros and ones, so the excited stripe runs
    into recovering tissue on one side only and its free end rotates. With `(a, b, d, epsilon) = (0.6, 0.05, 1, 0.02)`
    the spiral is stable for `gamma = 1`. With `(0.7, 0.05, 1, 0.08)` and `gamma = 3` it breaks up into spatiotemporal
    chaos. The source runs a domain of 300 by 300, and the default lattice covers 192 by 192 with a spacing of 3, wide
    enough for the stable spiral. The system has the excitation `medium.u` and the recovery `medium.w`.

    `simulate()` runs to time 400 in frames 4 apart by default.

    Args:
        shape:
            The number of rows and columns of the lattice with zero-flux edges.

        spacing:
            The distance between neighbouring sites.

        d:
            The diffusion of the excitation.

        a:
            The inverse slope of the threshold.

        b:
            The offset of the threshold.

        epsilon:
            The ratio of the time scales of the recovery and the excitation.

        gamma:
            The exponent of the excitation in the recovery.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Barkley 1991
        - Datseris and Parlitz 2022

    Examples:
        >>> from skcomplex.systems.biology.physiology import BarkleySystem
        >>> BarkleySystem(shape=(20, 20), gamma=3.0).prepare().system_.get_params()['equations__gamma']
        3.0
    """

    _horizon = np.arange(101) * 4.0

    _topics = ('field', 'excitable media', 'spirals', 'spatiotemporal chaos', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        spacing: float = 3.0,
        d: float = 1.0,
        a: float = 0.6,
        b: float = 0.05,
        epsilon: float = 0.02,
        gamma: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BARKLEY_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='medium',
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
        self.shape: Sequence[int] = shape
        self.spacing = spacing
        self.d = d
        self.a = a
        self.b = b
        self.epsilon = epsilon
        self.gamma = gamma

    def _get_space(self) -> LatticeSpace:
        """Return the reflecting lattice of the shape and the spacing."""
        rows, columns = self.shape
        return LatticeSpace((rows, columns), boundary='reflecting', spacing=self.spacing)

    def _get_states(self) -> dict[str, object]:
        """Return the excitation on one half and the recovery on the other."""
        rows, columns = self.shape
        u, w = np.zeros(self.shape), np.zeros(self.shape)
        u[:, : columns // 2] = 1.0
        w[: rows // 2, :] = 1.0
        return {'u': u, 'w': w}

    def _get_parameters(self) -> dict[str, object]:
        """Return the parameters of the kinetics."""
        return {'a': self.a, 'b': self.b, 'epsilon': self.epsilon, 'gamma': self.gamma}

    def _get_equations(self) -> Equations:
        """Return the cubic excitation and its slow recovery."""
        return {
            'u': lambda s: s.target.u * (1 - s.target.u) * (s.target.u - (s.target.w + s.b) / s.a),
            'w': lambda s: s.epsilon * (s.target.u**s.gamma - s.target.w),
        }

    def _get_diffusivities(self) -> dict[str, float]:
        """Return the diffusion coefficient of the excitation."""
        return {'u': self.d}
