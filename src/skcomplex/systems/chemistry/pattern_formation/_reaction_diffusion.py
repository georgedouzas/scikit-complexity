"""Reaction-diffusion fields whose sites react and whose states diffuse."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import laplacian
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, check_random_state
from ...general.dynamics import ReactionDiffusionSystem
from ...general.reactions import ReactionInteraction
from ..common.kinetics import CubicAutocatalysisInteraction

GRAY_SCOTT_SOLVER = RungeKuttaSolver(dt=1.0)
BRUSSELATOR_SOLVER = RungeKuttaSolver(dt=0.01)
SCHNAKENBERG_SOLVER = RungeKuttaSolver(dt=0.005)


class BrusselatorElement(Element):
    """Reactor of the Brusselator, the concentrations `u` and `v` of its intermediates.

    The reactions `A -> U`, `B + U -> V + D`, `2U + V -> 3U`, and `U -> E` of `BrusselatorSystem` change the
    concentrations, with the buffered reactants `A` and `B` held at the supplies `a` and `b`, the rate constants of the
    feed and the conversion. On a lattice the reactor is a field of sites, and the diffusions hold `Du` and `Dv`.

    Args:
        label:
            The label of the reactor or the field.

        u:
            The initial concentration of `u`.

        v:
            The initial concentration of `v`.

        space:
            The lattice of the sites, or `None` for one well-mixed reactor.

    Examples:
        >>> from skcomplex.systems.chemistry.pattern_formation import BrusselatorElement
        >>> BrusselatorElement('cell').v
        3.0
    """

    def __init__(
        self,
        label: str,
        *,
        u: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        v: Annotated[object, RealSet.closed_open(0, oo)] = 3.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.u = u
        self.v = v


class GrayScottSystem(ReactionDiffusionSystem):
    """The Gray-Scott reaction-diffusion system, seeded in its middle.

    It grows spots that replicate.

    Every site of a periodic lattice runs the kinetics of `CubicAutocatalysisSystem`, the cubic autocatalysis of the
    activator on the substrate, the feed `F` of the substrate, and the removal `F + k` of the activator, and both
    diffuse. The substrate is `cells.u` and the activator `cells.v`. The interaction `flow` holds the feed rate `F`,
    since the feed and the washouts of both species run at it, and the decay holds the kill rate `k`.

    `simulate()` runs to time 2000 in frames 20 apart by default.

    Args:
        shape:
            The number of rows and columns of the periodic lattice.

        Du:
            The diffusion of the substrate `u`.

        Dv:
            The diffusion of the activator `v`.

        F:
            The feed rate.

        k:
            The kill rate.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Gray and Scott 1984
        - Pearson 1993

    Examples:
        >>> from skcomplex.systems.chemistry.pattern_formation import GrayScottSystem
        >>> GrayScottSystem(shape=(32, 32), F=0.04).prepare().system_.get_params()['flow__F']
        0.04
    """

    _horizon = np.arange(101) * 20.0

    _topics = ('field', 'reaction-diffusion', 'self-replication', 'pde')

    @staticmethod
    def _get_u_diffusion(s: SimpleNamespace) -> Expression:
        """Return the diffusion coefficient `Du` of the diffusion."""
        return s.Du

    @staticmethod
    def _get_v_diffusion(s: SimpleNamespace) -> Expression:
        """Return the diffusion coefficient `Dv` of the diffusion."""
        return s.Dv

    @staticmethod
    def _get_flow(s: SimpleNamespace) -> list[RateLaw]:
        """Return the feed of the substrate and the washouts of both species at the feed rate `F`."""
        return [RateLaw(s.target.u, s.F * (1 - s.target.u)), RateLaw(s.target.v, -s.F * s.target.v)]

    @staticmethod
    def _get_noise(shape: tuple[int, ...], scale: float, random_state: int | np.random.Generator | None) -> Array:
        """Return small uniform noise of a shape."""
        return scale * check_random_state(random_state).uniform(-1.0, 1.0, size=shape)

    def __init__(
        self,
        *,
        shape: Sequence[int] = (128, 128),
        Du: float = 0.16,
        Dv: float = 0.08,
        F: float = 0.035,
        k: float = 0.065,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = GRAY_SCOTT_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='cells',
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
        self.Du = Du
        self.Dv = Dv
        self.F = F
        self.k = k

    def _get_reactions(self) -> list[Interaction]:
        """Return the reactions and the flow of the Gray-Scott system at every site of `cells`.

        The flow runs at the feed rate `F` and the decay at the kill rate `k`.
        """
        return [
            CubicAutocatalysisInteraction('autocatalysis', target='cells', substrate='u', autocatalyst='v'),
            Interaction('flow', roles={'target': 'cells'}, params={'F': self.F}, laws=GrayScottSystem._get_flow),
            ReactionInteraction('decay', target='cells', reactants={'v': 1}, k=self.k),
        ]

    def _get_space(self) -> LatticeSpace:
        """Return the periodic lattice of the shape."""
        return LatticeSpace(tuple(self.shape))

    def _get_states(self) -> dict[str, object]:
        """Return the fields seeded in their middle."""
        shape = tuple(self.shape)
        u, v = np.ones(shape), np.zeros(shape)
        middle = tuple(slice(size // 2 - size // 10, size // 2 + size // 10) for size in shape)
        u[middle], v[middle] = 0.5, 0.25
        noise = GrayScottSystem._get_noise(shape, 0.01, self.random_state)
        return {'u': u + noise, 'v': v + np.abs(noise)}

    def _get_parameters(self) -> dict[str, object]:
        """Return the diffusivities."""
        return {'Du': self.Du, 'Dv': self.Dv}

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the diffusivities `Du` and `Dv` of the sites."""
        return {'u': GrayScottSystem._get_u_diffusion, 'v': GrayScottSystem._get_v_diffusion}

    def _get_equation_interactions(self) -> list[Interaction]:
        """Return the reactions and the flow at every site."""
        return self._get_reactions()


class BrusselatorSystem(BaseSystem):
    """The Brusselator, in one well-mixed reactor or at every site of a lattice where its intermediates diffuse.

    The reactions `A -> U`, `B + U -> V + D`, `2U + V -> 3U`, and `U -> E` with the buffered reactants `A` and `B`
    give `du/dt = a - (b + 1) u + u^2 v` and `dv/dt = b u - u^2 v`, with the steady state `(a, b / a)`. In one
    reactor the concentrations oscillate on a limit cycle when `b > 1 + a**2`, and they are `reactor.u` and
    `reactor.v`. On a periodic lattice both intermediates diffuse, so small noise around the steady state grows into a
    Turing pattern when `v` diffuses fast enough, and the concentrations are `cells.u` and `cells.v`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        shape:
            The number of rows and columns of the periodic lattice, or `None` for one well-mixed reactor.

        a:
            The constant supply of the first reactant, the feed of `u`.

        b:
            The constant supply of the second reactant, the conversion of `u` into `v`.

        Du:
            The diffusion of `u` on the lattice.

        Dv:
            The diffusion of `v` on the lattice.

        u:
            The initial concentration of `u`, or `None` for the steady state `a` with small noise.

        v:
            The initial concentration of `v`, or `None` for the steady state `b / a`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Prigogine and Lefever 1968
        - Datseris and Parlitz 2022
        - Gros 2015
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.chemistry.pattern_formation import BrusselatorSystem
        >>> BrusselatorSystem(shape=(8, 8), b=2.5).prepare().system_.get_params()['conversion__k']
        2.5
        >>> BrusselatorSystem(shape=None, u=1.0, v=1.0).prepare().system_.elements[0].label
        'reactor'
    """

    _horizon = np.arange(101.0)

    _topics = ('ode', 'field', 'reaction-diffusion', 'Turing', 'oscillation', 'limit cycle', 'autocatalysis', 'pde')

    def _get_diffusions(self) -> list[Interaction]:
        """Return the diffusions of `u` and `v` on the field `cells`, at the coefficients `Du` and `Dv`."""
        return [
            Interaction(
                'u_diffusion',
                roles={'target': 'cells'},
                params={'Du': self.Du},
                laws=lambda s: [RateLaw(s.target.u.diff(s.t), s.Du * laplacian(s.target.u))],
            ),
            Interaction(
                'v_diffusion',
                roles={'target': 'cells'},
                params={'Dv': self.Dv},
                laws=lambda s: [RateLaw(s.target.v.diff(s.t), s.Dv * laplacian(s.target.v))],
            ),
        ]

    def _get_reactions(self, target: str) -> list[ReactionInteraction]:
        """Return the reactions of the Brusselator in the reactor or at every site of the field, at the supplies."""
        return [
            ReactionInteraction('feed', target=target, products={'u': 1}, k=self.a),
            ReactionInteraction('conversion', target=target, reactants={'u': 1}, products={'v': 1}, k=self.b),
            CubicAutocatalysisInteraction('autocatalysis', target=target, substrate='v', autocatalyst='u'),
            ReactionInteraction('decay', target=target, reactants={'u': 1}),
        ]

    def __init__(
        self,
        *,
        shape: Sequence[int] | None = (64, 64),
        a: float = 1.0,
        b: float = 3.0,
        Du: float = 1.0,
        Dv: float = 8.0,
        u: float | None = None,
        v: float | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BRUSSELATOR_SOLVER,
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
        self.a = a
        self.b = b
        self.Du = Du
        self.Dv = Dv
        self.u = u
        self.v = v

    def _check(self) -> None:
        """Raise an error for a lattice shape or a supply `a` the system cannot take.

        Raises:
            ValidationError:
                The shape is neither `None` nor positive sizes, or `a` is not positive, named in the message.
        """
        super()._check()
        if self.shape is not None and (
            not isinstance(self.shape, Sequence) or not all(isinstance(size, int) and size > 0 for size in self.shape)
        ):
            error_msg = f'The shape of the system {self.label!r} must be positive sizes or None, not {self.shape!r}.'
            raise ValidationError(error_msg)
        if self.a <= 0:
            error_msg = f'The supply a of the system {self.label!r} must be positive, not {self.a!r}.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the reactor or the field near its steady state, its reactions, and its diffusions."""
        shape = () if self.shape is None else tuple(self.shape)
        space = None if self.shape is None else LatticeSpace(shape)
        target = 'reactor' if self.shape is None else 'cells'
        u = self.a + GrayScottSystem._get_noise(shape, 0.01, self.random_state) if self.u is None else self.u
        v = self.b / self.a + np.zeros(shape) if self.v is None else self.v
        cells = BrusselatorElement(target, u=u, v=v, space=space)
        diffusions = [] if self.shape is None else self._get_diffusions()
        return System(self.label, elements=[cells], interactions=[*self._get_reactions(target), *diffusions])


class SchnakenbergSystem(ReactionDiffusionSystem):
    """The Schnakenberg reaction-diffusion system.

    It forms Turing patterns from noise when `Dv >> Du`.

    The steady state `u = a + b`, `v = b / (a + b)^2` is stable without diffusion and unstable to perturbations of a
    band of wavelengths with it. The concentrations are `cells.u` and `cells.v`.

    `simulate()` runs to time 200 in frames 5 apart by default.

    Args:
        shape:
            The number of sites along every dimension of the periodic lattice.

        a:
            The production of `u`.

        b:
            The production of `v`.

        Du:
            The diffusion of the activator `u`.

        Dv:
            The diffusion of the inhibitor `v`.

        spacing:
            The distance between sites.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
        - Schnakenberg 1979
        - Turing 1952
        - Murray 2003

    Examples:
        >>> from skcomplex.systems.chemistry.pattern_formation import SchnakenbergSystem
        >>> SchnakenbergSystem(shape=(8, 8)).prepare().system_.get_params()['equations__Dv']
        40.0
    """

    _horizon = np.arange(41) * 5.0

    _topics = ('field', 'reaction-diffusion', 'Turing', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        a: float = 0.1,
        b: float = 0.9,
        Du: float = 1.0,
        Dv: float = 40.0,
        spacing: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SCHNAKENBERG_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='cells',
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
        self.a = a
        self.b = b
        self.Du = Du
        self.Dv = Dv
        self.spacing = spacing

    def _get_reactions(self) -> list[ReactionInteraction]:
        """Return the reactions of the Schnakenberg system at every site of `cells`, at the productions `a` and `b`."""
        return [
            ReactionInteraction('production_u', target='cells', products={'u': 1}, k=self.a),
            ReactionInteraction('decay', target='cells', reactants={'u': 1}),
            CubicAutocatalysisInteraction('autocatalysis', target='cells', substrate='v', autocatalyst='u'),
            ReactionInteraction('production_v', target='cells', products={'v': 1}, k=self.b),
        ]

    def _get_space(self) -> LatticeSpace:
        """Return the periodic lattice of the shape."""
        return LatticeSpace(tuple(self.shape))

    def _get_states(self) -> dict[str, object]:
        """Return the fields near their steady state."""
        shape = tuple(self.shape)
        steady_u, steady_v = self.a + self.b, self.b / (self.a + self.b) ** 2
        return {
            'u': steady_u * (1 + GrayScottSystem._get_noise(shape, 0.01, self.random_state)),
            'v': np.full(shape, steady_v),
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the diffusivities."""
        return {'Du': self.Du, 'Dv': self.Dv}

    def _get_diffusivities(self) -> dict[str, Callable[[SimpleNamespace], object]]:
        """Return the diffusivities `Du` and `Dv` of the sites."""
        return {'u': GrayScottSystem._get_u_diffusion, 'v': GrayScottSystem._get_v_diffusion}

    def _get_equation_interactions(self) -> list[ReactionInteraction]:
        """Return the reactions at every site."""
        return self._get_reactions()
