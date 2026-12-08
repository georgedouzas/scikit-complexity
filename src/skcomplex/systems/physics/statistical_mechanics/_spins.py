"""Statistical mechanics systems.

The module covers the Ising, Potts, and XY spin systems, with their spins and their Monte Carlo sampling.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from functools import partial
from numbers import Integral
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, oo
from sage.sets.real_set import RealSet

from ....core import systems
from ....core.components.elements import Element
from ....core.components.laws.utils import neighbors, where
from ....core.components.spaces import BaseSpace, LatticeSpace, Neighborhood, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, MetropolisSolver
from ....core.errors import ValidationError
from ....core.types import Indices, Observable, Period, Role, check_random_state
from ..common.spins import ThermalSamplingInteraction

INITIALS = ('random', 'up')
SAMPLERS = ('metropolis', 'glauber', 'heat-bath')
MIN_STATES = 2


class IsingSpinElement(Element):
    """Ising spins, up at 1 or down at -1.

    An `IsingSamplingInteraction` flips the spins by Monte Carlo sweeps, with the coupling, the field, and the
    temperature of the interaction.

    Args:
        label:
            The label of the spin or the lattice of spins.

        spin:
            The initial spin, 1 or -1, or one spin per site.

        space:
            The lattice or network of the spins, or `None` for one spin.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import IsingSpinElement
        >>> IsingSpinElement('spin').spin
        1.0
    """

    def __init__(self, label: str, *, spin: object = 1.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.spin = spin


class PottsSpinElement(Element):
    """Spins of the q-state Potts system, each in a state from 0 to `q - 1`.

    A `PottsSamplingInteraction` redraws the states by Monte Carlo sweeps, with the coupling and the temperature of the
    interaction.

    Args:
        label:
            The label of the spin or the lattice of spins.

        color:
            The initial state, or one state per site.

        space:
            The lattice of the spins, or `None` for one spin.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import PottsSpinElement
        >>> PottsSpinElement('spin', color=2.0).color
        2.0
    """

    def __init__(self, label: str, *, color: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.color = color


class XYSpinElement(Element):
    """Planar spin of the XY system, an angle `theta`.

    An `XYSamplingInteraction` rotates the angles by Monte Carlo sweeps, with the coupling and the temperature of the
    interaction.

    Args:
        label:
            The label of the spin or the lattice group.

        theta:
            The initial angle.

        space:
            The lattice of the spins, or `None` for one spin.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import XYSpinElement
        >>> XYSpinElement('spin', theta=1.5).theta
        1.5
    """

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.theta = theta


class IsingSamplingInteraction(ThermalSamplingInteraction):
    """Boltzmann weight of Ising spins `s = ±1`, whose local energy is `-J s sum_j s_j - h s`.

    The coupling `J`, the field `h`, and the temperature are parameters of the interaction, and the `MetropolisSolver`
    of the system flips the spins, `MetropolisSolver(moves={'spins.spin': 'flip'})`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of spins.

        J:
            The coupling between neighbouring spins.

        h:
            The external field.

        temperature:
            The temperature in units of the coupling, which a schedule can change during a run.

        state:
            The name of the state that holds the spin.

    Examples:
        >>> from types import SimpleNamespace
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.systems.physics.statistical_mechanics import IsingSamplingInteraction
        >>> ising = IsingSamplingInteraction('ising', target='spins')
        >>> other = SimpleNamespace(spin=var('t'))
        >>> ising.energy(SimpleNamespace(target=SimpleNamespace(spin=var('s'), other=other), J=1, h=var('h')))
        -h*s - s*neighbors(t, kind='sum')
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        J: float = 1.0,
        h: float = 0.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 2.0,
        state: str = 'spin',
    ) -> None:
        super().__init__(label, target=target, state=state, energy=self._get_energy, temperature=temperature)
        self.J = J
        self.h = h

    def _get_energy(self, namespace: SimpleNamespace) -> Expression:
        """Return the local energy `-J s sum_j s_j - h s` of a spin."""
        spin, other = getattr(namespace.target, self.state), getattr(namespace.target.other, self.state)
        return -namespace.J * spin * neighbors(other) - namespace.h * spin


class PottsSamplingInteraction(ThermalSamplingInteraction):
    """Boltzmann weight of Potts spins in states `0` to `q - 1`, whose local energy is `-J` times the like neighbours.

    The coupling `J` and the temperature are parameters of the interaction, and the `MetropolisSolver` of the system
    proposes states drawn from the `q` states, `MetropolisSolver(moves={'spins.color': 'random-value'},
    values={'spins.color': range(q)})`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of spins.

        q:
            The number of states.

        J:
            The coupling between neighbouring spins.

        temperature:
            The temperature in units of the coupling, which a schedule can change during a run.

        state:
            The name of the state that holds the spin.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics._spins import PottsSamplingInteraction
        >>> PottsSamplingInteraction('potts', target='spins', q=4).q
        4
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        q: int = 3,
        J: float = 1.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 1.0,
        state: str = 'color',
    ) -> None:
        super().__init__(label, target=target, state=state, energy=self._get_energy, temperature=temperature)
        self.q = q
        self.J = J

    def _get_energy(self, namespace: SimpleNamespace) -> Expression:
        """Return the local energy `-J` times the number of neighbours in the spin's state."""
        color, other = getattr(namespace.target, self.state), getattr(namespace.target.other, self.state)
        return -namespace.J * neighbors(where(other == color, 1, 0))


class XYSamplingInteraction(ThermalSamplingInteraction):
    """Boltzmann weight of planar spins at angles `theta`, whose local energy is `-J sum_j cos(theta - theta_j)`.

    The coupling `J` and the temperature are parameters of the interaction, and the `MetropolisSolver` of the system
    rotates the angles by a uniform number in `[-width, width]`, `MetropolisSolver(moves={'spins.theta': 'rotate'},
    width=1.0)`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of spins.

        J:
            The coupling between neighbouring spins.

        temperature:
            The temperature in units of the coupling, which a schedule can change during a run.

        state:
            The name of the state that holds the angle.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics._spins import XYSamplingInteraction
        >>> XYSamplingInteraction('xy', target='spins').state
        'theta'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        J: float = 1.0,
        temperature: Annotated[float, RealSet.open(0, oo)] = 0.5,
        state: str = 'theta',
    ) -> None:
        super().__init__(label, target=target, state=state, energy=self._get_energy, temperature=temperature)
        self.J = J

    def _get_energy(self, namespace: SimpleNamespace) -> Expression:
        """Return the local energy `-J sum_j cos(theta - theta_j)` of a spin."""
        angle, other = getattr(namespace.target, self.state), getattr(namespace.target.other, self.state)
        return -namespace.J * neighbors(cos(angle - other))


class IsingSystem(systems.BaseSystem):
    """The Ising system on a two-dimensional torus or on the nodes of a graph.

    On the square torus the system orders below the critical temperature `2 / ln(1 + sqrt 2)`. On a graph the critical
    temperature is set by the degrees of the nodes, such as `2 / ln 2` on a random 4-regular graph in the Bethe
    approximation.

    One unit of time is one sweep of updates, by checkerboard on the torus and by the classes of a proper coloring on a
    graph. The system has the spins `spins.spin`, in node order on a graph, and records the observable `energy`, the
    total energy `-J sum s_i s_j - h sum s_i` over the neighbour pairs.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        shape:
            The side of the square lattice, or its shape, when no graph is given.

        graph:
            The graph whose nodes hold the spins, or `None` for the lattice of `shape`.

        temperature:
            The temperature in units of the coupling, which can change during a run.

        J:
            The coupling between neighbouring spins.

        h:
            The external field.

        initial:
            `'random'` for random spins or `'up'` for all spins up.

        sampler:
            The acceptance rule, `'metropolis'`, `'glauber'`, or `'heat-bath'`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the random initial spins, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the energy.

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
            The solver of the problem: `'auto'` for the Metropolis sweeps of the sampler, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The shape, the graph, the initial spins, or the sampler is invalid, named in the message.

    References:
        - Ising 1925
        - Onsager 1944
        - Jensen 2023
        - Argun et al. 2021
        - Dorogovtsev, Goltsev, and Mendes 2008

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.physics.statistical_mechanics import IsingSystem
        >>> IsingSystem(shape=8, temperature=1.5).prepare().system_.interactions[0].temperature
        1.5
        >>> IsingSystem(graph=nx.cycle_graph(10)).prepare().simulate(horizon=0).get_values('spins.spin').shape[1]
        10
    """

    _horizon = np.arange(201.0)

    _topics = ('lattice', 'network', 'Monte Carlo', 'phase transition', 'spins')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 64,
        graph: nx.Graph | None = None,
        temperature: float = 2.0,
        J: float = 1.0,
        h: float = 0.0,
        initial: str = 'random',
        sampler: str = 'metropolis',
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
        self.shape = shape
        self.graph = graph
        self.temperature = temperature
        self.J = J
        self.h = h
        self.initial = initial
        self.sampler = sampler

    @staticmethod
    def _get_square(shape: int | Sequence[int]) -> tuple[int, ...]:
        """Return the shape of a square lattice of a side, or a given shape."""
        if isinstance(shape, Sequence):
            return tuple(int(item) for item in shape)
        return (int(shape), int(shape))

    @staticmethod
    def _get_pairs(space: LatticeSpace) -> Indices:
        """Return the pairs of neighbouring sites of a lattice, one row per pair."""
        return np.array(space.prepare()._get_neighbor_pairs(), dtype=np.intp).reshape(-1, 2)

    @staticmethod
    def _get_edges(graph: nx.Graph) -> Indices:
        """Return the pairs of nodes joined by an edge, by their positions in node order, one row per edge."""
        index = {node: position for position, node in enumerate(graph.nodes)}
        return np.array([(index[first], index[second]) for first, second in graph.edges], dtype=np.intp).reshape(-1, 2)

    @staticmethod
    def _get_energy(pairs: Indices, J: float, h: float, t: float, values: Mapping[str, object]) -> float:
        """Return the total energy `-J sum s_i s_j - h sum s_i` of the spins."""
        del t
        spins = np.asarray(values['spins.spin'], dtype=float)
        first, second = pairs[:, 0], pairs[:, 1]
        return float(-J * (spins[first] * spins[second]).sum() - h * spins.sum())

    @staticmethod
    def _check_shape(owner: str, shape: object) -> None:
        """Raise an error for a shape that is not a positive side or a sequence of positive sides.

        Args:
            owner:
                The name of the system, named in the message.

            shape:
                The shape of the lattice.

        Raises:
            ValidationError:
                The shape is invalid, named in the message.
        """
        sides = shape if isinstance(shape, Sequence) else (shape,)
        if not sides or not all(isinstance(side, Integral) and int(side) > 0 for side in sides):
            error_msg = f'The shape of {owner} is {shape!r}. Give a positive side or a sequence of positive sides.'
            raise ValidationError(error_msg)

    @staticmethod
    def _check_choice(owner: str, name: str, value: object, choices: Sequence[str]) -> None:
        """Raise an error for a string option that is none of its choices.

        Args:
            owner:
                The name of the system, named in the message.

            name:
                The name of the option.

            value:
                The value of the option.

            choices:
                The values the option takes.

        Raises:
            ValidationError:
                The option is invalid, named in the message.
        """
        if value not in choices:
            error_msg = f'The {name} of {owner} is {value!r}. Use one of {", ".join(map(repr, choices))}.'
            raise ValidationError(error_msg)

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The shape, the graph, the initial spins, or the sampler is invalid, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        IsingSystem._check_shape(owner, self.shape)
        if self.graph is not None and not isinstance(self.graph, nx.Graph):
            error_msg = f'The graph of {owner} is {self.graph!r}. Give a NetworkX graph or None.'
            raise ValidationError(error_msg)
        IsingSystem._check_choice(owner, 'initial', self.initial, INITIALS)
        IsingSystem._check_choice(owner, 'sampler', self.sampler, SAMPLERS)

    def _build_system(self) -> systems.System:
        """Return the Ising spins of a torus or a graph, all up or random at the start."""
        if self.graph is None:
            space: BaseSpace = LatticeSpace(IsingSystem._get_square(self.shape))
            pairs = IsingSystem._get_pairs(space)
            size = math.prod(IsingSystem._get_square(self.shape))
            solver = MetropolisSolver(moves={'spins.spin': 'flip'}, rule=self.sampler)
        else:
            space = NetworkSpace(self.graph)
            pairs = IsingSystem._get_edges(self.graph)
            size = self.graph.number_of_nodes()
            solver = MetropolisSolver(
                moves={'spins.spin': 'flip'},
                rule=self.sampler,
                schedule='colored',
                neighborhood=Neighborhood('adjacency'),
            )
        spins = (
            np.ones(size) if self.initial == 'up' else check_random_state(self.random_state).choice([-1.0, 1.0], size)
        )
        energy = Observable('energy', function=partial(IsingSystem._get_energy, pairs, self.J, self.h))
        sampling = IsingSamplingInteraction(
            'sampling',
            target='spins',
            J=self.J,
            h=self.h,
            temperature=self.temperature,
        )
        return systems.System(
            self.label,
            elements=[IsingSpinElement('spins', spin=spins, space=space)],
            interactions=[sampling],
            solver=solver,
            observables=() if self.observables else (energy,),
        )


class PottsSystem(systems.BaseSystem):
    """The q-state Potts system on a torus.

    The system orders below the critical temperature `1 / ln(1 + sqrt q)`.

    The system has the states `spins.color` and records the observable `energy`, the total energy
    `-J sum delta(s_i, s_j)` over the neighbour pairs of the lattice.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        shape:
            The side of the square lattice, or its shape.

        q:
            The number of states.

        temperature:
            The temperature in units of the coupling.

        J:
            The coupling between neighbouring spins.

        sampler:
            The acceptance rule, `'metropolis'`, `'glauber'`, or `'heat-bath'`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the random initial states, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the energy.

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
            The solver of the problem: `'auto'` for the Metropolis sweeps of the sampler, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The shape, the number of states, or the sampler is invalid, named in the message.

    References:
        - Potts 1952
        - Wu 1982

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import PottsSystem
        >>> PottsSystem(shape=8, q=4).prepare().system_.interactions[0].q
        4
    """

    _horizon = np.arange(201.0)

    _topics = ('lattice', 'Monte Carlo', 'phase transition', 'spins')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 64,
        q: int = 3,
        temperature: float = 1.0,
        J: float = 1.0,
        sampler: str = 'heat-bath',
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
        self.shape = shape
        self.q = q
        self.temperature = temperature
        self.J = J
        self.sampler = sampler

    @staticmethod
    def _get_energy(pairs: Indices, J: float, t: float, values: Mapping[str, object]) -> float:
        """Return the total energy `-J sum delta(s_i, s_j)` of the states."""
        del t
        colors = np.asarray(values['spins.color'], dtype=float)
        first, second = pairs[:, 0], pairs[:, 1]
        return float(-J * (colors[first] == colors[second]).sum())

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The shape, the number of states, or the sampler is invalid, named in the message.
        """
        super()._check()
        owner = self._get_owner()
        IsingSystem._check_shape(owner, self.shape)
        if not isinstance(self.q, int) or self.q < MIN_STATES:
            error_msg = f'The q of {owner} is {self.q!r}. Give a number of states of at least 2.'
            raise ValidationError(error_msg)
        IsingSystem._check_choice(owner, 'sampler', self.sampler, SAMPLERS)

    def _build_system(self) -> systems.System:
        """Return the q-state Potts system on a torus, which orders below the temperature `1 / ln(1 + sqrt q)`."""
        shape = IsingSystem._get_square(self.shape)
        colors = check_random_state(self.random_state).integers(0, self.q, size=shape).astype(float)
        space = LatticeSpace(shape)
        energy = Observable('energy', function=partial(PottsSystem._get_energy, IsingSystem._get_pairs(space), self.J))
        sampling = PottsSamplingInteraction(
            'sampling',
            target='spins',
            q=self.q,
            J=self.J,
            temperature=self.temperature,
        )
        return systems.System(
            self.label,
            elements=[PottsSpinElement('spins', color=colors.ravel(), space=space)],
            interactions=[sampling],
            solver=MetropolisSolver(
                moves={'spins.color': 'random-value'},
                rule=self.sampler,
                values={'spins.color': tuple(float(value) for value in range(self.q))},
            ),
            observables=() if self.observables else (energy,),
        )


class XYSystem(systems.BaseSystem):
    """The XY system of planar spins on a torus.

    Its vortices bind below the Kosterlitz-Thouless point.

    The system has the angles `spins.theta` and records the observable `energy`, the total energy
    `-J sum cos(theta_i - theta_j)` over the neighbour pairs of the lattice.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        shape:
            The side of the square lattice, or its shape.

        temperature:
            The temperature in units of the coupling.

        J:
            The coupling between neighbouring spins.

        width:
            The largest change of a proposed rotation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the random initial angles, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the energy.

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
            The solver of the problem: `'auto'` for the Metropolis rotations of `width`, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The shape is invalid, named in the message.

    References:
        - Kosterlitz and Thouless 1973
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import XYSystem
        >>> XYSystem(shape=8).prepare().system_.solver.width
        1.0
    """

    _horizon = np.arange(201.0)

    _topics = ('lattice', 'Monte Carlo', 'vortices', 'spins')

    def __init__(
        self,
        *,
        shape: int | Sequence[int] = 64,
        temperature: float = 0.5,
        J: float = 1.0,
        width: float = 1.0,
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
        self.shape = shape
        self.temperature = temperature
        self.J = J
        self.width = width

    @staticmethod
    def _get_energy(pairs: Indices, J: float, t: float, values: Mapping[str, object]) -> float:
        """Return the total energy `-J sum cos(theta_i - theta_j)` of the angles."""
        del t
        angles = np.asarray(values['spins.theta'], dtype=float)
        first, second = pairs[:, 0], pairs[:, 1]
        return float(-J * np.cos(angles[first] - angles[second]).sum())

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The shape is invalid, named in the message.
        """
        super()._check()
        IsingSystem._check_shape(self._get_owner(), self.shape)

    def _build_system(self) -> systems.System:
        """Return the planar spins of a torus at random angles."""
        shape = IsingSystem._get_square(self.shape)
        angles = check_random_state(self.random_state).uniform(0, 2 * np.pi, size=shape)
        space = LatticeSpace(shape)
        energy = Observable('energy', function=partial(XYSystem._get_energy, IsingSystem._get_pairs(space), self.J))
        return systems.System(
            self.label,
            elements=[XYSpinElement('spins', theta=angles.ravel(), space=space)],
            interactions=[XYSamplingInteraction('sampling', target='spins', J=self.J, temperature=self.temperature)],
            solver=MetropolisSolver(moves={'spins.theta': 'rotate'}, width=self.width),
            observables=() if self.observables else (energy,),
        )
