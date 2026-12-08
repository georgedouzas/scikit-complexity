"""Quantum wave systems.

The Schrödinger equation runs as two real fields or as a particle on the sites of a lattice.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from sage.all__sagemath_symbolics import CC, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import BaseInteraction, Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import laplacian, local_operator
from ....core.components.spaces import BaseSpace, LatticeSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SplitSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role
from ..common.quantum import DissipatorLaw, GeneratorLaw, SubsystemElement

FORMULATIONS = ('fields', 'operators')
FIELD_SOLVER = SplitSolver(method='etdrk4', dt=0.01)


class SiteElement(SubsystemElement):
    """Single particle on the sites of a lattice or a network.

    Its basis state `k` is the particle at site `k`.

    Its laws read the operators `laplacian`, `adjacency`, and `potential` of its Hilbert space.

    Args:
        label:
            The label of the particle.

        psi:
            The state in the Hilbert space: the initial site, or a vector of amplitudes over the sites.

        dimension:
            The dimension of the Hilbert space, the number of sites, or `None` for no space.

        operators:
            The matrix of every local operator by name and whether it is Hermitian, such as `{'z': (matrix, True)}`.

        basis:
            The index of every basis state by label, such as `{'up': 0, 'down': 1}`.

        display:
            The operator whose expectation visuals show for a group, or `None` for the probabilities of the basis
            states, `None` by default.

    Examples:
        >>> from skcomplex.systems.physics.waves._quantum import SiteElement
        >>> SiteElement('particle', 3).psi
        3
    """

    _visual = ('expectations', {})

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 0,
        *,
        dimension: int | None = None,
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] | None = None,
        basis: Mapping[str, int] | None = None,
        display: str | None = None,
    ) -> None:
        super().__init__(label)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display


class WaveFunctionElement(Element):
    """Sites of the wave function `psi = u + i w` of a particle.

    Every site holds the real and imaginary parts of the wave function there, and `SchrodingerInteraction` holds the
    potential.

    Args:
        label:
            The label of the wave function.

        u:
            The initial real part, one value per site or one for all.

        w:
            The initial imaginary part, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.physics.waves import WaveFunctionElement
        >>> WaveFunctionElement('site', u=1.0).u
        1.0
    """

    def __init__(self, label: str, *, u: object = 0.0, w: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u
        self.w = w


class SchrodingerInteraction(Interaction):
    """The Schrödinger equation `i psi' = -D laplacian(psi) + V psi` of a wave function `psi = u + i w`.

    The real and imaginary parts of the target follow `u' = -D laplacian(w) + V w` and `w' = D laplacian(u) - V u`,
    where `V` is the potential at every site.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the wave function, with the real part `u` and the imaginary part `w`.

        D:
            The coefficient of the kinetic energy, `hbar / (2 m)`.

        V:
            The potential, one value per site of the target or one for all.

    Examples:
        >>> from skcomplex.systems.physics.waves import SchrodingerInteraction
        >>> SchrodingerInteraction('evolution', target='packet').D
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D: Annotated[float, RealSet.open(0, oo)] = 0.5,
        V: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D = D
        self.V = V

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the real and imaginary parts of the wave function of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        u, w, V = s.target.u, s.target.w, s.V
        self.laws_ = [
            RateLaw(u.diff(t), -s.D * laplacian(w) + V * w),
            RateLaw(w.diff(t), s.D * laplacian(u) - V * u),
        ]


class LatticeHamiltonianInteraction(Interaction):
    """Hamiltonian `-D laplacian + V` of a particle on the sites of a lattice.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle, whose Hilbert space holds the operators `laplacian` and `potential`.

        D:
            The coefficient of the Laplacian, `ħ / (2 m)`.

    Examples:
        >>> from skcomplex.systems.physics.waves import LatticeHamiltonianInteraction
        >>> LatticeHamiltonianInteraction('kinetic', target='packet').D
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        D: Annotated[float, RealSet.open(0, oo)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the Hamiltonian of the particle.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        psi = context.target.psi
        self.laws_ = [
            GeneratorLaw(-context.D * local_operator(psi, 'laplacian') + local_operator(psi, 'potential')),
        ]


class PositionDephasingInteraction(Interaction):
    """Dephasing of a particle in the position basis.

    There is one dissipator per site projector at the rate `gamma`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle, whose Hilbert space holds the site projectors `site_<k>`.

        gamma:
            The dephasing rate.

        n_sites:
            The number of sites.

    Examples:
        >>> from skcomplex.systems.physics.waves import PositionDephasingInteraction
        >>> PositionDephasingInteraction('dephasing', target='packet', gamma=0.5).gamma
        0.5
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        n_sites: int = 1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.n_sites = n_sites

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the dissipators of the site projectors.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        psi = context.target.psi
        self.laws_ = [DissipatorLaw(local_operator(psi, f'site_{site}'), context.gamma) for site in range(self.n_sites)]


class SchrodingerSystem(BaseSystem):
    """A Gaussian wave packet that follows the Schrödinger equation.

    The packet is written as its real and imaginary parts.

    The wave function `psi = u + i w` follows `psi_t = i D laplacian(psi) - i V psi`, written as `u_t = -D laplacian(w)
    + V w` and `w_t = D laplacian(u) - V u`, on a periodic lattice with spectral derivatives. In units with `ħ = 1`,
    `D = 1 / (2 m)`. The potential is the harmonic well `V = omega² x² / (4 D)`, or zero for a free packet. A free
    packet of momentum `k` moves at the group velocity `2 D k` and spreads, and its norm `sum(u² + w²)` is conserved.

    The operator formulation builds the same particle as one quantum subsystem whose basis states are the sites, with
    the Hamiltonian `-D laplacian + V` of the same spectral Laplacian, normalised so that `|psi|²` is the probability of
    every site. It runs with the quantum solvers, and it accepts position dephasing at the rate `gamma`, which turns the
    state into a density matrix. The system has the real part `packet.u` and the imaginary part `packet.w` of the wave
    function, or the quantum state `<label>.state` of the operator formulation.

    `simulate()` runs to time 4 in frames 0.1 apart by default.

    Args:
        n_sites:
            The number of sites of the periodic lattice.

        length:
            The length of the periodic box, centered on 0.

        D:
            The coefficient of the Laplacian, `ħ / (2 m)`.

        momentum:
            The mean wave number of the packet.

        width:
            The width of the packet.

        omega:
            The angular frequency of the harmonic well.

        formulation:
            `'fields'` for two real fields, or `'operators'` for a particle on the sites of the lattice.

        gamma:
            The rate of position dephasing of the operator formulation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem: `'auto'` for exponential steps of 0.01 of the fields and the quantum solver of
            the operators, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The formulation is unknown, or the field formulation has a dephasing rate.

    References:
        - Schrödinger 1926
        - Schwichtenberg 2020

    Examples:
        >>> from skcomplex.systems.physics.waves import SchrodingerSystem
        >>> SchrodingerSystem(n_sites=64).prepare().system_.elements[0].space.discretization
        'spectral'
    """

    _horizon = np.arange(41) * 0.1

    _topics = ('waves', 'field', 'pde', 'quantum', 'spectral')

    @staticmethod
    def _get_lattice_laplacian(lattice: LatticeSpace) -> npt.NDArray[np.float64]:
        """Return the Laplacian of a prepared lattice.

        The Laplacian is spectral when the lattice is periodic and of finite differences otherwise.
        """
        size = int(lattice.size_)
        laplacian = np.zeros((size, size))
        for axis, (length, spacing) in enumerate(zip(lattice.shape_, lattice.spacings_, strict=True)):
            if lattice.periodic_:
                waves = 2 * np.pi * np.fft.fftfreq(length, d=spacing)
                line = np.fft.ifft(-(waves[:, None] ** 2) * np.fft.fft(np.eye(length), axis=0), axis=0).real
            else:
                line = (np.eye(length, k=-1) - 2 * np.eye(length) + np.eye(length, k=1)) / spacing**2
            term: npt.NDArray[np.floating] = np.ones((1, 1))
            for index, item in enumerate(lattice.shape_):
                term = np.kron(term, line if index == axis else np.eye(item))
            laplacian += term
        return laplacian

    @staticmethod
    def _get_site_space(
        space: BaseSpace,
        potential: npt.ArrayLike | None = None,
        *,
        projectors: bool = False,
    ) -> dict[str, Any]:
        """Return the keywords of the Hilbert space of a particle on the sites of a lattice or a network.

        Its basis state `k` is site `k`, and its dimension is the number of sites. Its operators are the Laplacian,
        `laplacian`, the adjacency of the neighbouring sites, `adjacency`, with a potential of every site the operator
        `potential` with the potential on its diagonal, and with projectors the projector `site_<k>` on every site `k`.
        The Laplacian of a lattice is spectral when the lattice is periodic and of finite differences otherwise, with
        the spacing of the lattice, and the Laplacian of a network is its graph Laplacian. Another space raises a
        `ValidationError`. The keywords are those of `SiteElement`, to unpack into it.
        """
        if not isinstance(space, LatticeSpace | NetworkSpace):
            error_msg = f'A particle on sites needs a LatticeSpace or a NetworkSpace, not {space!r}.'
            raise ValidationError(error_msg)
        prepared = space.prepare()
        size = int(prepared.size_)
        adjacency = np.zeros((size, size))
        for first, second in prepared._get_neighbor_pairs():
            adjacency[first, second] = adjacency[second, first] = 1.0
        laplacian = (
            SchrodingerSystem._get_lattice_laplacian(prepared)
            if isinstance(prepared, LatticeSpace)
            else adjacency - np.diag(adjacency.sum(axis=1))
        )
        operators = {'laplacian': (laplacian, True), 'adjacency': (adjacency, True)}
        if potential is not None:
            operators['potential'] = (np.diag(np.broadcast_to(np.asarray(potential, dtype=float), (size,))), True)
        for site in range(size if projectors else 0):
            operators[f'site_{site}'] = (sp.csr_array(([1.0], ([site], [site])), shape=(size, size)), True)
        return {'dimension': size, 'operators': operators, 'basis': {}, 'display': None}

    def __init__(
        self,
        *,
        n_sites: int = 256,
        length: float = 40.0,
        D: float = 0.5,
        momentum: float = 2.0,
        width: float = 1.0,
        omega: float = 0.0,
        formulation: str = 'fields',
        gamma: float = 0.0,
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
        self.n_sites = n_sites
        self.length = length
        self.D = D
        self.momentum = momentum
        self.width = width
        self.omega = omega
        self.formulation = formulation
        self.gamma = gamma

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The formulation is unknown, or the field formulation has a dephasing rate, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        if self.formulation not in FORMULATIONS:
            error_msg = f'The formulation of {owner} is {self.formulation!r}. Use one of {", ".join(FORMULATIONS)}.'
            raise ValidationError(error_msg)
        if self.formulation == 'fields' and self.gamma:
            error_msg = f'The gamma of {owner} is {self.gamma!r}. Give gamma > 0 only with the operator formulation.'
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a Gaussian wave packet that follows the Schrödinger equation."""
        spacing = self.length / self.n_sites
        positions = spacing * np.arange(self.n_sites) - self.length / 2
        envelope = np.exp(-(positions**2) / (4 * self.width**2)) / (2 * np.pi * self.width**2) ** 0.25
        psi = envelope * np.exp(1j * self.momentum * positions)
        potential = self.omega**2 * positions**2 / (4 * self.D)
        space = LatticeSpace(self.n_sites, spacing=spacing, discretization='spectral')
        if self.formulation == 'operators':
            amplitudes = psi / np.linalg.norm(psi)
            interactions: list[BaseInteraction] = [
                LatticeHamiltonianInteraction('kinetic', target='packet', D=self.D),
            ]
            if self.gamma > 0:
                interactions.append(
                    PositionDephasingInteraction('dephasing', target='packet', gamma=self.gamma, n_sites=self.n_sites),
                )
            return System(
                self.label,
                elements=[
                    SiteElement(
                        'packet',
                        amplitudes,
                        **self._get_site_space(space, potential, projectors=self.gamma > 0),
                    ),
                ],
                interactions=interactions,
            )
        packet = WaveFunctionElement('packet', u=psi.real, w=psi.imag, space=space)
        evolution = SchrodingerInteraction('evolution', target='packet', D=self.D, V=potential)
        return System(
            self.label,
            elements=[packet],
            interactions=[evolution],
            solver=FIELD_SOLVER,
        )
