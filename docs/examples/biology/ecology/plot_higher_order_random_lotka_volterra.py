"""
# Random Lotka-Volterra community with higher-order interactions

Every species of a community feels the combined effect of every pair of other species, through coefficients
drawn at random with a competitive mean (Sidhom and Galla 2024). The abundances settle at a unique fixed point where
some species have gone extinct, and the distribution of the survivors is a clipped Gaussian that the dynamic mean-field
theory of the paper predicts.
"""

# %%
# The example builds `HigherOrderRandomLotkaVolterraSystem`, with the parameters of the paper for third-order
# interactions, `mu = -4`, `sigma = 1`, and uncorrelated coefficients. It has 100 species here to keep the page quick,
# half the 200 of the paper, so its tensor holds a million entries, and an adaptive solver takes the long steps the slow
# approach allows. The primary view shows the abundances.

import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import comb
from scipy.stats import norm

from shared.biology.populations import LogisticGrowthInteraction
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import contraction
from skcomplex.core.engine.backends import BaseBackend, NumpyBackend
from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class TripletInteraction(Interaction):
    """Interactions of every species with the pairs of other species.

    They add `dx_i/dt += x_i sum_(j<k) a_ijk x_j x_k`.

    The coefficient `a_ijk` is the effect of the combination of the species `j` and `k` on the growth of the species
    `i` (Sidhom and Galla 2024, Eq. 2). The tensor holds it for both orders of the pair, `a_ijk = a_ikj`, so the sum
    over the sets `j < k` is half the contraction of the tensor with the abundances, and it holds 0 where indices
    coincide.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of species.

        a:
            The coupling tensor of order 3, with one index per species, or a number for every entry.

        state:
            The name of the state that holds the abundance of a species.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: object = 0.0,
        state: str = 'x',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.state = state

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of every species from the pairs of other species.

        Args:
            context:
                The namespace of the species, the time `t`, and the tensor.
        """
        super()._prepare(context)
        abundance = getattr(context.target, self.state)
        self.laws_ = [RateLaw(abundance, abundance * contraction(context.a, abundance, abundance) / 2)]


class HigherOrderRandomLotkaVolterraSystem(BaseSystem):
    """A random Lotka-Volterra community with third-order interactions.

    The abundances follow `dx_i/dt = x_i (k - x_i + sum_(j<k) a_ijk x_j x_k)` (Sidhom and Galla 2024, Eq. 2), where the
    sum runs over the pairs of other species. The coefficients are Gaussian with mean `mu / binom(N - 1, 2)` and
    variance `3 sigma^2 / (2 binom(N - 1, 2))`, and the three coefficients of a set of three species have the
    correlation `gamma` (Eqs. 4 and 5). The defaults are the competitive community of the paper's Fig. 2, 200 species
    with uncorrelated coefficients at `mu = -4` and `sigma = 1`, in its phase with a unique stable fixed point, where
    the theory gives a fraction `0.928` of surviving species and a mean abundance `0.392`. The paper does not state the
    distribution of the initial abundances, which are drawn uniformly from the interval from 0 to 1. The system has the
    abundances `species.x` of the members of the group `species`, the growth `growth`, and the interactions `triplets`,
    whose tensor is the parameter `triplets.a`.

    Args:
        n_species:
            The number of species.

        mu:
            The mean of the interactions, negative for competition.

        sigma:
            The heterogeneity of the interactions.

        gamma:
            The correlation of the three coefficients of a set of three species, from `-1/2` to 1, where 1 gives every
            species of a set the same coefficient.

        k:
            The growth rate at low abundance, which is also the carrying capacity without interactions.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator that draws the tensor and the initial abundances.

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
        - Sidhom and Galla 2024
    """

    _topics = ('random community', 'Lotka-Volterra', 'higher-order interactions', 'coupling tensor', 'ode')

    def __init__(
        self,
        *,
        n_species: int = 200,
        mu: float = -4.0,
        sigma: float = 1.0,
        gamma: float = 0.0,
        k: float = 1.0,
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
        self.n_species = n_species
        self.mu = mu
        self.sigma = sigma
        self.gamma = gamma
        self.k = k

    @staticmethod
    def _draw_tensor(
        size: int,
        mu: float,
        sigma: float,
        gamma: float,
        rng: np.random.Generator,
    ) -> npt.NDArray[np.float64]:
        """Return the coupling tensor with the moments and the correlation of the source.

        They follow equations 4 and 5 of Sidhom and Galla.
        """
        pairs = comb(size - 1, 2)
        correlation = (1 - gamma) * np.eye(3) + gamma * np.ones((3, 3))
        triples = np.array(list(combinations(range(size), 3)))
        values = rng.multivariate_normal(
            np.full(3, mu / pairs),
            1.5 * sigma**2 / pairs * correlation,
            size=len(triples),
        )
        tensor = np.zeros((size, size, size))
        for position in range(3):
            i, j, k = (triples[:, (position + shift) % 3] for shift in range(3))
            tensor[i, j, k] = tensor[i, k, j] = values[:, position]
        return tensor

    def _build_system(self) -> System:
        """Return the system of a random Lotka-Volterra community of third order.

        Its interactions are of third order.
        """
        rng = check_random_state(self.random_state)
        tensor = self._draw_tensor(self.n_species, self.mu, self.sigma, self.gamma, rng)
        species = Element('species', values={'x': rng.random(self.n_species)}, n_members=self.n_species)
        return System(
            self.label,
            elements=[species],
            interactions=[
                LogisticGrowthInteraction('growth', target='species', r=self.k, K=self.k),
                TripletInteraction('triplets', target='species', a=tensor, state='x'),
            ],
        )


SYSTEM = 'higher_order_random_lotka_volterra'
MU, SIGMA, EXTINCT = -4.0, 1.0, 1e-6

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
solver = ScipyODESolver('RK45', rtol=1e-6, atol=1e-9)
trajectory = (
    HigherOrderRandomLotkaVolterraSystem(n_species=100, random_state=0)
    .set_params(solver=solver)
    .prepare()
    .simulate(horizon=np.arange(101) * 10, observers=[observer])
)

# %%
# Survivors against the theory
# ----------------------------
# At the fixed point a species has the abundance `x* = max(1 + mu M^2 + z sigma_s, 0)` for a standard Gaussian `z`,
# with `sigma_s^2 = 3 sigma^2 q^2 / 2` (Eqs. 11 and 14). The species with `z` below `z1 = -(1 + mu M^2) / sigma_s` go
# extinct, so `phi = I_0(z1)` survive. The theory gives `M` and `q` from `I_1(z1)` and `I_2(z1)` (Eqs. 17, 18, and 23).
# The histogram of the survivors should follow the Gaussian, and the mean abundance should approach `M`.


def integral(order, z1):
    """Return the integral of `(z - z1)^order` over the standard Gaussian above `z1`, Eq. 18."""
    return quad(lambda z: (z - z1) ** order * norm.pdf(z), z1, np.inf)[0]


def mean_abundance(z1):
    """Return the mean abundance of the threshold `z1`, the root of Eq. 23 that the dynamics reach."""
    linear = z1 / integral(1, z1)
    return (-linear - np.sqrt(linear**2 - 4 * MU)) / (2 * MU)


def heterogeneity(z1):
    """Return the `sigma` of the threshold `z1` with uncorrelated coefficients, Eq. 32."""
    return np.sqrt(2 / 3) * integral(1, z1) / (mean_abundance(z1) * integral(2, z1))


z1 = brentq(lambda z: heterogeneity(z) - SIGMA, -6.0, -0.84)
M = mean_abundance(z1)
q = M**2 * integral(2, z1) / integral(1, z1) ** 2
sigma_s = np.sqrt(1.5) * SIGMA * q
abundances = trajectory.get_values('species.x')
final = abundances[-1]
fig, (mean, histogram) = plt.subplots(1, 2, figsize=(10, 4))
mean.plot(trajectory.times, abundances.mean(axis=1), label='mean abundance')
mean.plot(trajectory.times, (abundances > EXTINCT).mean(axis=1), label='surviving fraction')
mean.axhline(M, color='C0', linestyle='--')
mean.axhline(integral(0, z1), color='C1', linestyle='--')
mean.set_xlabel('time')
mean.set_title('The community settles at the predicted values')
mean.legend()
values = np.linspace(0.0, final.max(), 200)
histogram.hist(final[final > EXTINCT], bins=20, density=True, alpha=0.6, label='survivors')
histogram.plot(values, norm.pdf(values, 1 + MU * M**2, sigma_s) / integral(0, z1), color='k', label='theory, Eq. 14')
histogram.set_xlabel('abundance at the fixed point')
histogram.set_ylabel('density')
histogram.set_title(f'{np.mean(final > EXTINCT):.1%} survive, the theory gives {integral(0, z1):.1%}')
histogram.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the tensor has the moments and correlations of Sidhom and
# Galla, and the random community matches their theory.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


SYSTEMS_PRECISE = ScipyODESolver(rtol=1e-9, atol=1e-11)


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=0)


MEAN_ABUNDANCE = 0.3924


ABUNDANCE_PRECISION = 0.01


FRACTION_PRECISION = 0.02


SURVIVING_FRACTION = 0.9276


check_system(HigherOrderRandomLotkaVolterraSystem(n_species=100, random_state=0))

# Check that the coefficients have the moments of Sidhom and Galla, equation 4, and 0 on repeated indices.
size = 60
tensor = (
    HigherOrderRandomLotkaVolterraSystem(n_species=size, mu=-4.0, sigma=1.0, gamma=0.0, random_state=0)
    .prepare()
    .system_.interactions[1]
    .a
)
i, j, k = np.indices(tensor.shape)
distinct = (i != j) & (i != k) & (j != k)
pairs = comb(size - 1, 2)
assert np.all(tensor[~distinct] == 0)
np.testing.assert_array_equal(tensor, tensor.transpose(0, 2, 1))
np.testing.assert_allclose(
    tensor[distinct].mean(),
    -4.0 / pairs,
    rtol=0.0,
    atol=4 * np.sqrt(1.5 / pairs / distinct.sum()),
)
np.testing.assert_allclose(tensor[distinct].var(), 1.5 / pairs, rtol=0.02, atol=0.0)

# Check that the coefficients of a set of three species have the correlation of Sidhom and Galla, equation 5.
for gamma in [-0.5, 0.0, 1.0]:
    size = 40
    tensor = (
        HigherOrderRandomLotkaVolterraSystem(n_species=size, mu=0.0, sigma=1.0, gamma=gamma, random_state=0)
        .prepare()
        .system_.interactions[1]
        .a
    )
    i, j, k = np.indices(tensor.shape)
    ordered = (i < j) & (j < k)
    correlation = np.corrcoef(tensor[i[ordered], j[ordered], k[ordered]], tensor[j[ordered], i[ordered], k[ordered]])
    np.testing.assert_allclose(correlation[0, 1], gamma, rtol=0.0, atol=0.02)

# Check that one seed repeats the tensor and the initial abundances, and another seed changes them.
first = HigherOrderRandomLotkaVolterraSystem(n_species=10, random_state=3).prepare().system_
again = HigherOrderRandomLotkaVolterraSystem(n_species=10, random_state=3).prepare().system_
other = HigherOrderRandomLotkaVolterraSystem(n_species=10, random_state=4).prepare().system_
np.testing.assert_array_equal(first.interactions[1].a, again.interactions[1].a)
np.testing.assert_array_equal(first.elements[0].values['x'], again.elements[0].values['x'])
assert not np.array_equal(first.interactions[1].a, other.interactions[1].a)

# Check that with a tensor of zeros every species converges to its carrying capacity within 1e-6.
system = HigherOrderRandomLotkaVolterraSystem(n_species=8, mu=0.0, sigma=0.0, k=1.5, random_state=0).prepare().system_
assert np.all(system.interactions[1].a == 0)
final = _run_with_solver(system, 40.0, 1.0, SYSTEMS_PRECISE).get_values('species.x')[-1]
np.testing.assert_allclose(final, 1.5, atol=1e-6)

# Check that an experiment sets the tensor parameter, so two tensors give different final abundances.
system = HigherOrderRandomLotkaVolterraSystem(n_species=8, random_state=0).prepare().system_
rows = [{'triplets.a': np.zeros((8, 8, 8))}, {'triplets.a': -np.ones((8, 8, 8))}]
result = sweep(system, rows, scoring={'x': 'species.x'}, horizon=np.arange(2) * 20.0)
final = result['score_x']
np.testing.assert_allclose(final[0], 1.0, atol=1e-3)
assert np.all(final[1] < final[0])

# Check that random communities stay finite, with the surviving fraction and mean abundance of the paper's theory.
# Eight communities of 60 species stand for the twenty of 200 of the paper, to keep the run short.
drawn = [HigherOrderRandomLotkaVolterraSystem(n_species=60, random_state=seed).prepare().system_ for seed in range(8)]
rows = [{'triplets.a': system.interactions[1].a, 'species.x': system.elements[0].values['x']} for system in drawn]
solver = ScipyODESolver('RK45', rtol=1e-6, atol=1e-9)
result = sweep(drawn[0].set_params(solver=solver), rows, scoring={'x': 'species.x'}, horizon=np.arange(2) * 1000.0)
final = result['score_x']
assert np.all(np.isfinite(final))
assert np.all(final >= 0)
np.testing.assert_allclose(np.mean(final > EXTINCT), SURVIVING_FRACTION, rtol=0.0, atol=FRACTION_PRECISION)
np.testing.assert_allclose(np.mean(final), MEAN_ABUNDANCE, rtol=0.0, atol=ABUNDANCE_PRECISION)

# Check that the rate of a species is `x_i sum_(j<k) a_ijk x_j x_k` over the pairs of other species.
rng = np.random.default_rng(0)
size = 6
tensor = np.zeros((size, size, size))
for i in range(size):
    for j, k in combinations(set(range(size)) - {i}, 2):
        tensor[i, j, k] = tensor[i, k, j] = rng.normal()
x = rng.random(size)
species = Element('species', values={'x': x}, n_members=size)
triplets = TripletInteraction('triplets', target='species', a=tensor, state='x')
problem = (
    PassCompiler(backend=NumpyBackend()).prepare(System(elements=[species], interactions=[triplets])).apply().problem_
)
rate = problem.states.read(problem.drift(0.0, problem.initial_state, problem.initial_parameters), 'species.x')
expected = [
    x[i] * sum(tensor[i, j, k] * x[j] * x[k] for j, k in combinations(set(range(size)) - {i}, 2)) for i in range(size)
]
np.testing.assert_allclose(rate, expected, atol=1e-12)
