"""
# Asymmetric diluted Hopfield network

Four thousand neurons with sparse asymmetric couplings recall a stored pattern: started with an overlap of 0.3 with
the first of ten patterns, their overlap grows within a few parallel updates and settles near 0.92.
"""

# %%
# Every neuron reads about `K = 50` others, the network stores `p = 0.2 K = 10` patterns, and the inverse temperature
# is `beta = 3 / K`. The blueprint shows the overlap with the first pattern over 20 parallel updates.

import functools
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
import scipy.sparse
from sage.all__sagemath_symbolics import ZZ, Expression
from scipy import integrate

from shared.checks import check_system
from shared.general.agents import ChoiceInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state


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
    """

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


SYSTEM = 'diluted_hopfield'
K, P, BETA = 50.0, 10, 3.0 / 50.0

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/overlap', name='overlap m', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
system = DilutedHopfieldSystem(
    n_neurons=4000,
    connectivity=K,
    load=0.2,
    temperature_scale=3.0,
    overlap=0.3,
    random_state=0,
)
trajectory = system.prepare().simulate(horizon=np.arange(21), observers=[observer])

# %%
# The annealed map of the overlap
# -------------------------------
# For large connectivity the local field along the pattern is Gaussian with mean `K m` and variance `K (p - m^2)`, so
# the overlap follows `m(t + 1) = f(m(t))` with `f(m) = E[tanh(beta (K m + sqrt(K (p - m^2)) z))]`, Eq. (6.55) of
# Bertin. The simulated overlaps should follow the iteration of `f`, and the pairs `(m(t), m(t + 1))` should lie on
# the curve `f`, reaching its stable fixed point where it crosses the diagonal.


def annealed(m):
    """Return the overlap after one parallel update in the annealed approximation."""
    spread = np.sqrt(K * (P - m**2))

    def integrand(z):
        return np.exp(-(z**2) / 2) * np.tanh(BETA * (K * m + spread * z)) / np.sqrt(2 * np.pi)

    return integrate.quad(integrand, -10, 10)[0]


overlaps = trajectory.get_values('overlap')
predicted = [overlaps[0]]
for _ in overlaps[1:]:
    predicted.append(annealed(predicted[-1]))
grid = np.linspace(0, 1, 101)
fig, (series, return_map) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, overlaps, 'o', label='simulation')
series.plot(trajectory.times, predicted, '--', color='black', label='annealed map')
series.set_xlabel('parallel update t')
series.set_ylabel('overlap m')
series.set_title('Recall of the first pattern')
series.legend()
return_map.plot(grid, [annealed(m) for m in grid], color='black', label='f(m)')
return_map.plot(grid, grid, ':', color='grey', label='m(t + 1) = m(t)')
return_map.plot(overlaps[:-1], overlaps[1:], 'o', label='simulation')
return_map.set_xlabel('m(t)')
return_map.set_ylabel('m(t + 1)')
return_map.set_title('Return map of the overlap')
return_map.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the overlap settles at the fixed point of the annealed
# mean-field equation.


def _hopfield_map(m, connectivity, n_patterns, beta):
    """Return the overlap after one step of the annealed approximation, equation (6.55) of Bertin."""
    spread = np.sqrt(connectivity * (n_patterns - m**2))

    def integrand(z):
        return np.exp(-(z**2) / 2) * np.tanh(beta * (connectivity * m + spread * z)) / np.sqrt(2 * np.pi)

    return integrate.quad(integrand, -10, 10)[0]


check_system(
    DilutedHopfieldSystem(n_neurons=4000, connectivity=K, load=0.2, temperature_scale=3.0, overlap=0.3, random_state=0),
)

# The overlap settles at the fixed point of the annealed map of Bertin within 0.05.
overlap = DilutedHopfieldSystem(random_state=0).prepare().simulate(horizon=np.arange(21.0)).get_values('overlap')
m = 0.3
for _ in range(50):
    m = _hopfield_map(m, 50.0, 10, 0.06)
assert abs(np.mean(overlap[-5:]) - m) <= 0.05
