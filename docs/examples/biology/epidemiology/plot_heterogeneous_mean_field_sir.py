"""
# Heterogeneous mean-field SIR

Above the epidemic threshold of a scale-free network, the infected densities of all degree classes rise and fall in
one outbreak while the susceptible densities fall to a plateau and the recovered densities rise to the final epidemic
size, the hubs fastest.
"""

# %%
# The example builds `HeterogeneousMeanFieldSIRSystem` on degrees from 3 to 30 with `P(k) ~ k^-2.5`, at a transmission
# rate per contact of 2.5 times the threshold `<k> / <k^2>` of the unit recovery rate. The observer saves every frame of
# the outbreak with the default blueprint, whose primary view holds the densities of the 28 degree classes.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.biology.networks import DegreeClassInfectionInteraction
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable


class ImmunizingDegreeClassElement(Element):
    """Susceptible, infected, and recovered densities of the nodes of one degree.

    The densities are in heterogeneous mean field.

    A susceptible node of degree `k` is infected at rate `beta k theta` and an infected node recovers at rate `mu`, so
    `d i_k / dt = -mu i_k + beta k s_k theta` and `d r_k / dt = mu i_k`. On an uncorrelated network, the probability
    that a contact of a susceptible node is infected is `theta = sum_k (k - 1) P(k) i_k / <k>`, a total over the
    degree classes, since an infected neighbour of degree `k` has at most `k - 1` other contacts. The classes are the
    members of a group, and the infections and the recoveries are interactions of the group, which
    `HeterogeneousMeanFieldSIRSystem` adds. `DegreeClassInfectionInteraction` holds the degree and its probability of
    every class.

    Args:
        label:
            The label of the class or the group of classes.

        s:
            The initial susceptible density.

        i:
            The initial infected density.

        r:
            The initial recovered density.

        n_members:
            The number of degree classes, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        s: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.999,
        i: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.001,
        r: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.s = s
        self.i = i
        self.r = r


def _get_infected_share(member: SimpleNamespace) -> Expression:
    """Return the share of the population a degree class holds as infected."""
    return member.infection.P * member.i


def _get_recovered_share(member: SimpleNamespace) -> Expression:
    """Return the share of the population a degree class holds as recovered."""
    return member.infection.P * member.r


class HeterogeneousMeanFieldSIRSystem(BaseSystem):
    """The SIR epidemic on an uncorrelated network of power-law degrees.

    It is in heterogeneous mean field.

    The degrees run from `k_min` to `k_max` with `P(k) ~ k^-exponent`. An outbreak grows when `beta / mu > <k> / (<k^2>
    - <k>)`, a threshold close to `<k> / <k^2>` on heterogeneous networks, which vanishes on scale-free networks as
    `k_max` grows. Below it the epidemic dies out after infecting a share of the order of the initial one, and above it
    a finite share of the population ends recovered. The hubs are infected first. The system has the densities
    `network.s`, `network.i`, and `network.r` of the degree classes from `k_min` to `k_max`, members of the group
    `network`, and the shares `infected` and `recovered` of the whole population, the last one the final epidemic size
    at the end of the outbreak.

    Args:
        exponent:
            The exponent of the degree distribution.

        k_min:
            The smallest degree.

        k_max:
            The largest degree.

        beta:
            The rate of transmission along one contact.

        mu:
            The recovery rate.

        infected:
            The initial infected density of every class.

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
        - Bertin 2021
        - Moreno, Pastor-Satorras, and Vespignani 2002
        - Barrat, Barthelemy, and Vespignani 2008
    """

    _topics = ('network', 'mean field', 'ode', 'epidemic threshold', 'scale-free', 'final size')

    def __init__(
        self,
        *,
        exponent: float = 2.5,
        k_min: int = 3,
        k_max: int = 100,
        beta: float = 0.1,
        mu: float = 1.0,
        infected: float = 0.0001,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('infected', _get_infected_share, group='network', kind='sum'),
            Observable('recovered', _get_recovered_share, group='network', kind='sum'),
        ),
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
        self.exponent = exponent
        self.k_min = k_min
        self.k_max = k_max
        self.beta = beta
        self.mu = mu
        self.infected = infected

    @staticmethod
    def _get_recovery(namespace: SimpleNamespace) -> Expression:
        """Return the recovery `mu i_k` of a degree class."""
        return namespace.get_value('mu') * namespace.get_value('network.i')

    def _build_system(self) -> System:
        """Return the system of the SIR epidemic on an uncorrelated power-law network."""
        degrees = np.arange(self.k_min, self.k_max + 1, dtype=float)
        weights = degrees**-self.exponent / np.sum(degrees**-self.exponent)
        classes = ImmunizingDegreeClassElement(
            'network',
            s=1.0 - self.infected,
            i=self.infected,
            r=0.0,
            n_members=len(degrees),
        )
        interactions = [
            DegreeClassInfectionInteraction(
                'infection',
                target='network',
                beta=self.beta,
                k=degrees,
                P=weights,
                compartments='sir',
            ),
            Interaction(
                'recovery',
                constants={'mu': self.mu},
                laws=lambda s: [
                    DynamicLaw(
                        target={s.get_value('network.i'): -1, s.get_value('network.r'): +1},
                        rate=self._get_recovery(s),
                        label='flow',
                    ),
                ],
            ),
        ]
        return System(self.label, components=[classes, *interactions])


SYSTEM = 'heterogeneous_mean_field_sir'

degrees = np.arange(3, 31, dtype=float)
probabilities = degrees**-2.5 / np.sum(degrees**-2.5)
first, second = np.sum(degrees * probabilities), np.sum(degrees**2 * probabilities)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    HeterogeneousMeanFieldSIRSystem(k_max=30, beta=2.5 * first / second)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(81) * 0.5)
)

# %%
# Final size against the transmission rate
# ----------------------------------------
# Linearizing the equations of the degree classes, an outbreak grows when `beta / mu > <k> / (<k^2> - <k>)`, close to
# `<k> / <k^2>` on this heterogeneous network. The final epidemic size of runs over a range of transmission rates
# should stay at the initial infected share below the threshold and grow continuously above it. In the outbreak shown
# above, the infected density of a degree class should peak earlier the larger its degree.

rates = np.linspace(0.2, 3.0, 15) * first / second
final_sizes = [
    HeterogeneousMeanFieldSIRSystem(k_max=30, beta=rate, infected=1e-6)
    .prepare()
    .simulate(horizon=np.arange(301.0))
    .get_values(
        'recovered',
    )[-1]
    for rate in rates
]
infected = trajectory.get_values('network.i')

fig, (sizes, timing) = plt.subplots(1, 2, figsize=(10, 4))
sizes.plot(rates, final_sizes, 'o-', label='simulated')
sizes.axvline(first / second, color='grey', linestyle='--', label='<k> / <k^2>')
sizes.axvline(first / (second - first), color='black', linestyle=':', label='<k> / (<k^2> - <k>)')
sizes.set_xlabel('transmission rate beta (mu = 1)')
sizes.set_ylabel('final epidemic size')
sizes.set_title('An outbreak above the threshold')
sizes.legend()
for degree in (3, 6, 12, 30):
    density = infected[:, degree - 3]
    timing.plot(trajectory.times, density / density.max(), label=f'k = {degree}')
timing.set_xlim(0, 20)
timing.set_xlabel('time')
timing.set_ylabel('infected density / its peak')
timing.set_title('Hubs are infected first')
timing.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, the final size is small below the threshold `<k> / <k^2>` and
# large above it, and `theta` grows at the rate of the linearized equation.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _degree_moments(exponent, k_min, k_max):
    """Return the degrees, their probabilities, and the first two moments of a power-law degree distribution."""
    degrees = np.arange(k_min, k_max + 1, dtype=float)
    probabilities = degrees**-exponent / np.sum(degrees**-exponent)
    return degrees, probabilities, np.sum(degrees * probabilities), np.sum(degrees**2 * probabilities)


check_system(HeterogeneousMeanFieldSIRSystem(k_max=30, beta=2.5 * first / second))
_, _, mean_degree, square_degree = _degree_moments(2.5, 3, 100)
for factor, below in [(0.5, True), (2.0, False)]:
    run = (
        HeterogeneousMeanFieldSIRSystem(beta=factor * mean_degree / square_degree, mu=1.0)
        .prepare()
        .simulate(horizon=np.arange(201.0))
    )
    final_size = run.get_values('recovered')[-1]
    assert run.get_values('infected')[-1] < 1e-6
    assert (final_size < 0.01) if below else (final_size > 0.05)

degrees, probabilities, mean_degree, square_degree = _degree_moments(2.5, 3, 100)
beta, mu = 0.13, 1.0
run = HeterogeneousMeanFieldSIRSystem(beta=beta, mu=mu, infected=1e-9).prepare().simulate(horizon=_frames(12, 0.5))
theta = run.get_values('network.i') @ ((degrees - 1) * probabilities) / mean_degree
selected = run.times >= 4
rate = np.polyfit(run.times[selected], np.log(theta[selected]), 1)[0]
linear = (beta * (square_degree - mean_degree) - mu * mean_degree) / mean_degree
assert abs(rate - linear) <= 0.03 * abs(linear)
