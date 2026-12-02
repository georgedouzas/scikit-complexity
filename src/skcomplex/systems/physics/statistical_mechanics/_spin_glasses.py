"""Lattice spin glasses.

The module covers Ising spins with quenched bond couplings, the Edwards-Anderson and Mattis systems.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core import systems
from ....core.components.elements import Element
from ....core.components.laws.utils import neighbors
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MetropolisSolver
from ....core.errors import ValidationError
from ....core.types import Observable, Role, check_random_state
from ..common.spins import ThermalSamplingInteraction

NEAREST = Neighborhood('lattice', {'offsets': ((-1, 0), (0, -1), (0, 1), (1, 0))})
DISORDERS = ('bimodal', 'gaussian')
METROPOLIS_SOLVER = MetropolisSolver(moves={'spins.spin': 'flip'}, neighborhood=NEAREST)


class BondSpinElement(Element):
    """Ising spin on a square lattice with quenched couplings to its four neighbours.

    Its local energy is `-s sum J_k s_k`.

    The couplings are quenched values of every site, so a bond between two sites is stored at both of them with the
    same value. A `BondSamplingInteraction` flips the spins by Metropolis Monte Carlo at its temperature, with the
    energy `-sum_<ij> J_ij s_i s_j - h sum_i s_i` and its field `h`.

    Args:
        label:
            The label of the spin or the lattice group.

        spin:
            The initial spin, 1 or -1.

        J_up:
            The coupling to the upper neighbour.

        J_left:
            The coupling to the left neighbour.

        J_right:
            The coupling to the right neighbour.

        J_down:
            The coupling to the lower neighbour.

        space:
            The lattice of the spins, or `None` for one spin.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import BondSpinElement
        >>> BondSpinElement('spin', J_left=-1.0).J_left
        -1.0
    """

    _visual = ('image', {'states': ('spin',), 'low': -1.0, 'high': 1.0})

    def __init__(
        self,
        label: str,
        *,
        spin: object = 1.0,
        J_up: object = 1.0,
        J_left: object = 1.0,
        J_right: object = 1.0,
        J_down: object = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.spin = spin
        self.J_up = J_up
        self.J_left = J_left
        self.J_right = J_right
        self.J_down = J_down


class MattisSpinElement(BondSpinElement):
    """Spin of the Mattis system.

    The bond spin also holds its quenched pattern `xi`, with couplings `J xi_i xi_j`.

    Args:
        label:
            The label of the spin or the lattice group.

        spin:
            The initial spin, 1 or -1.

        J_up:
            The coupling to the upper neighbour.

        J_left:
            The coupling to the left neighbour.

        J_right:
            The coupling to the right neighbour.

        J_down:
            The coupling to the lower neighbour.

        pattern:
            The quenched pattern `xi`, 1 or -1.

        space:
            The lattice of the spins, or `None` for one spin.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import MattisSpinElement
        >>> MattisSpinElement('spin', pattern=-1.0).pattern
        -1.0
    """

    _visual = ('image', {'states': ()})

    def __init__(
        self,
        label: str,
        *,
        spin: object = 1.0,
        J_up: object = 1.0,
        J_left: object = 1.0,
        J_right: object = 1.0,
        J_down: object = 1.0,
        pattern: object = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(
            label,
            spin=spin,
            J_up=J_up,
            J_left=J_left,
            J_right=J_right,
            J_down=J_down,
            space=space,
        )
        self.pattern = pattern


class BondSamplingInteraction(ThermalSamplingInteraction):
    """Metropolis sweeps of Ising spins with quenched couplings to their neighbours.

    The local energy is `-s (sum J_k s_k + h)`.

    The couplings `J_up`, `J_left`, `J_right`, and `J_down` are quenched values of every spin, in the order of the
    offsets of the von Neumann neighbourhood, and the field `h` and the temperature are parameters of the interaction.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the lattice group of spins.

        h:
            The external field.

        temperature:
            The temperature, which a schedule can change during a run.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import BondSamplingInteraction
        >>> BondSamplingInteraction('sampling', target='spins').state
        'spin'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        h: float = 0.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label, target=target, state='spin', energy=self._get_energy, temperature=temperature)
        self.h = h

    def _get_energy(self, namespace: SimpleNamespace) -> Expression:
        """Return the local energy `-s (sum_k J_k s_k + h)` of a spin."""
        s = namespace.target
        couplings = (s.J_up, s.J_left, s.J_right, s.J_down)
        neighbours = neighbors(s.spin, kind='each', neighborhood=NEAREST)
        return -s.spin * (
            sum(coupling * other for coupling, other in zip(couplings, neighbours, strict=True)) + namespace.h
        )


class EdwardsAndersonSystem(systems.BaseSystem):
    """The Edwards-Anderson spin glass on a periodic square lattice.

    The bonds are quenched and random.

    Every bond takes the coupling `+J` or `-J` with equal probability, or a Gaussian coupling of mean 0 and standard
    deviation `J`, drawn once. The magnetization stays near zero at every temperature, while at low temperature the
    spins freeze in random directions and the energy per spin approaches the ground-state energy, about `-1.40 J` for
    `+J` and `-J` bonds. One unit of time is one sweep of Metropolis updates. The system has the spins `spins.spin`, the
    couplings `spins.J_right` and `spins.J_down` of the bonds to the right and down, and the observable `magnetization`.

    Args:
        shape:
            The side of the square lattice, or its two sides.

        temperature:
            The temperature, which can change during a run.

        J:
            The scale of the couplings.

        h:
            The external field.

        disorder:
            `'bimodal'` for couplings `+J` and `-J`, or `'gaussian'` for Gaussian couplings.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the couplings and of the random initial spins.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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

    Raises:
        ValidationError:
            The disorder is neither `'bimodal'` nor `'gaussian'`.

    References:
        - Edwards and Anderson 1975
        - Bertin 2021
        - Binder and Young 1986

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import EdwardsAndersonSystem
        >>> sorted(set(EdwardsAndersonSystem(shape=8).prepare().system_.elements[0].J_right.tolist()))
        [-1.0, 1.0]
    """

    _topics = ('spin glass', 'disorder', 'lattice', 'Monte Carlo', 'spins')

    @staticmethod
    def _get_square(shape: int | Sequence[int]) -> tuple[int, int]:
        """Return the shape of a square lattice of a side, or a given shape of two sides."""
        if isinstance(shape, Sequence):
            rows, columns = (int(item) for item in shape)
            return rows, columns
        return int(shape), int(shape)

    @staticmethod
    def _check_shape(owner: str, shape: object) -> None:
        """Raise an error for a shape that is not a positive side or two positive sides.

        Raises:
            ValidationError:
                The shape is invalid, named in the message.
        """
        sides = shape if isinstance(shape, Sequence) else (shape,)
        if len(sides) not in (1, 2) or not all(isinstance(side, int) and side > 0 for side in sides):
            error_msg = f'The shape of {owner} is {shape!r}. Give a positive side or two positive sides.'
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The shape or the disorder is invalid, named in the message.
        """
        super()._check()
        EdwardsAndersonSystem._check_shape(self._get_owner(), self.shape)
        if self.disorder not in DISORDERS:
            error_msg = (
                f'The disorder of {self._get_owner()} is {self.disorder!r}. Use one of '
                f'{", ".join(map(repr, DISORDERS))}.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_bond_states(
        right: npt.NDArray[np.floating],
        down: npt.NDArray[np.floating],
    ) -> dict[str, npt.NDArray[np.floating]]:
        """Return the couplings of every site to its up, left, right, and down neighbours.

        The couplings come from the bonds right and down.
        """
        return {
            'J_up': np.roll(down, 1, axis=0),
            'J_left': np.roll(right, 1, axis=1),
            'J_right': right,
            'J_down': down,
        }

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 48,
        temperature: float = 0.8,
        J: float = 1.0,
        h: float = 0.0,
        disorder: str = 'bimodal',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 500,
        dt: float | None = 5,
        observables: Sequence[Observable] = (Observable('magnetization', group='spins', variable='spin'),),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = METROPOLIS_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.temperature = temperature
        self.J = J
        self.h = h
        self.disorder = disorder

    def _prepare(self, context: None = None) -> None:
        """Set the Edwards-Anderson spin glass on a periodic square lattice, with quenched random bonds.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        shape = EdwardsAndersonSystem._get_square(self.shape)
        rng = check_random_state(self.random_state)
        if self.disorder == 'bimodal':
            right, down = self.J * rng.choice([-1.0, 1.0], size=(2, *shape))
        else:
            right, down = self.J * rng.standard_normal((2, *shape))
        spins = rng.choice([-1.0, 1.0], size=shape)
        bonds = {name: np.ravel(value) for name, value in EdwardsAndersonSystem._get_bond_states(right, down).items()}
        group = BondSpinElement(
            'spins',
            spin=spins.ravel(),
            space=LatticeSpace(shape),
            **bonds,
        )
        self.system_ = systems.System(
            self.label,
            elements=[group],
            interactions=[BondSamplingInteraction('sampling', target='spins', h=self.h, temperature=self.temperature)],
        )


def _get_overlap(member: SimpleNamespace) -> Expression:
    """Return the overlap of a spin with its quenched pattern."""
    return member.spin * member.pattern


class MattisSpinGlassSystem(systems.BaseSystem):
    """The Mattis spin glass on a periodic square lattice.

    The couplings are `J_ij = J xi_i xi_j` of a pattern `xi`.

    The gauge change `sigma_i = xi_i s_i` maps the system at `h = 0` to the Ising system, so the overlap `m_xi = sum_i
    xi_i s_i / N` orders below the Ising critical temperature `2 J / ln(1 + sqrt 2)` while the magnetization averages to
    zero over the disorder. One unit of time is one sweep of Metropolis updates. The system has the spins `spins.spin`,
    the pattern `spins.pattern`, and the observables `magnetization` and `overlap`.

    Args:
        shape:
            The side of the square lattice, or its two sides.

        temperature:
            The temperature, which can change during a run.

        J:
            The coupling.

        h:
            The external field.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the pattern and of the random initial spins.

        until:
            The end time of a run.

        dt:
            The time between frames.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Mattis 1976
        - Bertin 2021

    Examples:
        >>> import numpy as np
        >>> from skcomplex.systems.physics.statistical_mechanics import MattisSpinGlassSystem
        >>> spins = MattisSpinGlassSystem(shape=8).prepare().system_.elements[0]
        >>> pattern = spins.pattern.reshape(8, 8)
        >>> bool(np.array_equal(spins.J_right.reshape(8, 8), pattern * np.roll(pattern, -1, axis=1)))
        True
    """

    _topics = ('spin glass', 'disorder', 'lattice', 'Monte Carlo', 'spins')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 48,
        temperature: float = 1.5,
        J: float = 1.0,
        h: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 300,
        dt: float | None = 2,
        observables: Sequence[Observable] = (
            Observable('magnetization', group='spins', variable='spin'),
            Observable('overlap', _get_overlap, group='spins'),
        ),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = METROPOLIS_SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.shape = shape
        self.temperature = temperature
        self.J = J
        self.h = h

    def _prepare(self, context: None = None) -> None:
        """Set the Mattis spin glass, whose bonds follow a quenched pattern.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        shape = EdwardsAndersonSystem._get_square(self.shape)
        rng = check_random_state(self.random_state)
        pattern = rng.choice([-1.0, 1.0], size=shape)
        right = self.J * pattern * np.roll(pattern, -1, axis=1)
        down = self.J * pattern * np.roll(pattern, -1, axis=0)
        spins = rng.choice([-1.0, 1.0], size=shape)
        bonds = {name: np.ravel(value) for name, value in EdwardsAndersonSystem._get_bond_states(right, down).items()}
        group = MattisSpinElement(
            'spins',
            spin=spins.ravel(),
            pattern=pattern.ravel(),
            space=LatticeSpace(shape),
            **bonds,
        )
        self.system_ = systems.System(
            self.label,
            elements=[group],
            interactions=[BondSamplingInteraction('sampling', target='spins', h=self.h, temperature=self.temperature)],
        )
