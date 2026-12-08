"""Neural network systems: the asymmetric diluted Hopfield network.

Its updates are parallel and stochastic.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import scipy.sparse
from sage.all__sagemath_symbolics import ZZ, Expression

from ....core.components.elements import Element
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, check_random_state
from ...general.agents import ChoiceInteraction


class DilutedNeuronElement(Element):
    """Binary neuron of an asymmetric diluted Hopfield network.

    It is updated in parallel with the others at every step.

    The logit choice of `DilutedHopfieldSystem` draws the value `s = ±1` of the neuron with probability
    `1 / (1 + exp(-2 s β h))`, where `h = Σ_j J_ij s_j` is its local field and the inverse temperature `β` is the
    intensity of the choice, so its mean is `tanh(β h)`.

    Args:
        label:
            The label of the neuron or the group.

        spin:
            The initial value, -1 or 1.

        n_members:
            The number of neurons, or `None` for one.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import DilutedNeuronElement
        >>> DilutedNeuronElement('neuron', spin=-1.0).spin
        -1.0
    """

    def __init__(
        self,
        label: str,
        *,
        spin: Annotated[object, ZZ] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.spin = spin


class DilutedHopfieldSystem(BaseSystem):
    """The asymmetric diluted Hopfield network.

    It recalls a stored pattern below its memory capacity. The network stores `p = load K` random patterns in the
    couplings `J_ij = C_ij Σ_μ ξ_i ξ_j`, where every `C_ij` is 1 with probability `K / N` independently of `C_ji`, so
    the couplings are sparse and asymmetric. All neurons update together at the inverse temperature
    `β = temperature_scale / K`. Started with an overlap `m` with the first pattern, the overlap follows
    `m(t + 1) = f(m(t))` for large `K`, which keeps a nonzero fixed point below the critical load `2 / π`. The system
    has the values `neurons.spin` and the observable `overlap`.

    `simulate()` runs to time 20 in frames 1 apart by default.

    Args:
        n_neurons:
            The number of neurons `N`.

        connectivity:
            The mean number `K` of inputs of a neuron.

        load:
            The ratio `p / K` of the number of patterns to the connectivity.

        temperature_scale:
            The product `β K` of the inverse temperature and the connectivity.

        overlap:
            The initial overlap with the first pattern.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Derrida, Gardner, and Zippelius 1987
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import DilutedHopfieldSystem
        >>> DilutedHopfieldSystem(
        ...     n_neurons=200, connectivity=10, random_state=0
        ... ).prepare().system_.elements[0].n_members
        200
    """

    _horizon = np.arange(21.0)

    _topics = ('neural network', 'associative memory', 'spin glass', 'discrete map')

    def __init__(
        self,
        *,
        n_neurons: int = 4000,
        connectivity: float = 50.0,
        load: float = 0.2,
        temperature_scale: float = 3.0,
        overlap: float = 0.3,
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
        self.n_neurons = n_neurons
        self.connectivity = connectivity
        self.load = load
        self.temperature_scale = temperature_scale
        self.overlap = overlap

    @staticmethod
    def _get_couplings(patterns: np.ndarray, connectivity: float, rng: np.random.Generator) -> scipy.sparse.csr_array:
        """Return the couplings `J_ij = C_ij Σ_μ ξ_i ξ_j` on a random digraph.

        The digraph has the mean in-degree `connectivity`.
        """
        size = patterns.shape[1]
        count = rng.binomial(size * (size - 1), min(connectivity / size, 1.0))
        pairs = np.unique(rng.integers(size, size=(count, 2)), axis=0)
        rows, columns = pairs[pairs[:, 0] != pairs[:, 1]].T
        values = (patterns[:, rows] * patterns[:, columns]).sum(axis=0).astype(float)
        return scipy.sparse.csr_array((values, (rows, columns)), shape=(size, size))

    @staticmethod
    def _get_overlap(spins: Array, *, pattern: Array) -> float:
        """Return the overlap `m = Σ_i ξ_i s_i / N` of the values `s` of the neurons with a stored pattern `ξ`."""
        return float(np.mean(pattern * spins))

    @staticmethod
    def _get_alignment(s: SimpleNamespace, option: float, *, couplings: scipy.sparse.csr_array) -> Expression:
        """Return the utility `s h` of a value `s` of a neuron in its local field, which the choice scales by `β`.

        The local field is `h = Σ_j J_ij s_j`.
        """
        return option * reduction(s.target.spin, weights=couplings)

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        n_patterns = max(1, round(self.load * self.connectivity))
        patterns = rng.choice([-1.0, 1.0], size=(n_patterns, self.n_neurons))
        spins = np.where(rng.random(self.n_neurons) < (1 + self.overlap) / 2, patterns[0], -patterns[0])
        neurons = DilutedNeuronElement('neurons', spin=spins, n_members=self.n_neurons)
        glauber = ChoiceInteraction(
            'glauber',
            target='neurons',
            state='spin',
            options=(-1.0, 1.0),
            utility=functools.partial(
                self._get_alignment,
                couplings=self._get_couplings(patterns, self.connectivity, rng),
            ),
            intensity=self.temperature_scale / self.connectivity,
        )
        overlap = Observable(
            'overlap',
            group='neurons',
            variable='spin',
            kind=functools.partial(self._get_overlap, pattern=patterns[0]),
        )
        return System(self.label, elements=[neurons], interactions=[glauber], observables=[overlap])
