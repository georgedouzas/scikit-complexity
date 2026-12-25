"""
# Kimura diffusion

Allele frequencies of many replicate populations drift at random and are pushed by selection, until each allele is
lost or fixed. The share of replicates in which the allele fixes is Kimura's fixation probability.
"""

# %%
# The example builds `KimuraDiffusionSystem` with 200 replicates starting at the frequency 0.1 with the scaled selection
# `N s = 2`, and integrates it by Euler-Maruyama steps of 0.001. The observer saves every frame with the default
# blueprint, whose primary view is the time series of the frequencies.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, NoiseLaw, RateLaw, UpdateLaw
from skcomplex.components.laws.utils import clip
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

KIMURA_DIFFUSION_SOLVER = SDESolver(dt=0.001)


class AlleleFrequencyElement(Element):
    """Frequency `x` of an allele in a population, which `KimuraDriftInteraction` moves by selection and drift.

    Args:
        label:
            The label of the allele or of the group of replicate populations.

        x:
            The initial frequency.

        n_members:
            The number of replicate populations, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed(0, 1)] = 0.5,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class KimuraDriftInteraction(Interaction):
    """Selection and genetic drift of an allele frequency, Kimura's diffusion.

    The population is large. The frequency follows the Itô equation `dx = N s x (1 - x) dt + sqrt(2 x (1 - x)) dW`,
    the continuum limit of the Moran process with the scaled selection `Ns`, in units of `N`
    generations. The frequencies 0 and 1, loss and fixation, are absorbing, and a boundary keeps the frequency between
    them.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the alleles, whose value is `x`.

        Ns:
            The scaled selection, the population size times the excess fitness.
    """

    _law_classes = (
        UpdateLaw,
        NoiseLaw,
        RateLaw,
    )

    def __init__(self, label: str, *, target: Role, Ns: float = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.Ns = Ns

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the selection, the drift, and the absorbing boundaries of the frequency.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, Ns = context.target.x, context.Ns
        variance = clip(x * (1 - x), low=0)
        self.laws_ = [
            DynamicLaw(target=x, rate=Ns * variance),
            DynamicLaw(target=x, noise=sqrt(2 * variance)),
            DynamicLaw(target=x, update=clip(x, low=0, high=1)),
        ]


class KimuraDiffusionSystem(BaseSystem):
    """Replicate populations whose allele frequencies diffuse by drift.

    The frequencies diffuse until the allele is lost or fixed.

    Each replicate follows `dx = N s x (1 - x) dt + sqrt(2 x (1 - x)) dW`, whose density obeys Kimura's diffusion
    equation `dp/dt = -N s d/dx [x (1 - x) p] + d^2/dx^2 [x (1 - x) p]`. Every replicate ends at loss or fixation, and
    an allele that starts at the frequency `x` fixes with the probability `(1 - exp(-N s x)) / (1 - exp(-N s))`, or `x`
    for a neutral allele. The system has the frequencies `alleles.x` of the replicates.

    Args:
        x:
            The initial frequency of the allele.

        Ns:
            The scaled selection, the population size times the excess fitness.

        replicates:
            The number of independent replicate populations.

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
        - Kimura 1955
        - Bertin 2021
    """

    _topics = ('population genetics', 'genetic drift', 'fixation', 'sde', 'diffusion')

    def __init__(
        self,
        *,
        x: float = 0.1,
        Ns: float = 2.0,
        replicates: int = 500,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = KIMURA_DIFFUSION_SOLVER,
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
        self.x = x
        self.Ns = Ns
        self.replicates = replicates

    def _build_system(self) -> System:
        """Return the system of replicate populations."""
        alleles = AlleleFrequencyElement('alleles', x=self.x, n_members=self.replicates)
        return System(
            self.label,
            elements=[alleles],
            interactions=[KimuraDriftInteraction('drift', target='alleles', Ns=self.Ns)],
        )


SYSTEM = 'kimura_diffusion'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.001)
trajectory = (
    KimuraDiffusionSystem(replicates=200, solver=solver, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201) * 0.05, observers=[observer])
)

# %%
# Fixation probability
# --------------------
# The share of fixed replicates should follow `(1 - exp(-N s x)) / (1 - exp(-N s))` as a function of the initial
# frequency `x`.

starts = np.linspace(0.1, 0.9, 5)
fixed = []
for start in starts:
    system = KimuraDiffusionSystem(x=start, replicates=500, solver=solver, random_state=1).prepare()
    run = system.simulate(horizon=np.arange(11.0))
    fixed.append((run.get_values('alleles.x')[-1] > 0.999).mean())
grid = np.linspace(0, 1, 100)
fig, (paths, probability) = plt.subplots(1, 2, figsize=(11, 4.5))
paths.plot(trajectory.times, trajectory.get_values('alleles.x')[:, :30], lw=0.6)
paths.set_xlabel('time (N generations)')
paths.set_ylabel('allele frequency')
paths.set_title('Drift to loss or fixation')
probability.plot(starts, fixed, 'o', label='replicates')
probability.plot(grid, (1 - np.exp(-2 * grid)) / (1 - np.exp(-2)), label='Kimura')
probability.set_xlabel('initial frequency')
probability.set_ylabel('fixation probability')
probability.set_title('N s = 2')
probability.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the share of fixed replicates is Kimura's probability
# `(1 - exp(-N s x)) / (1 - exp(-N s))`, and `x` when neutral.

check_system(KimuraDiffusionSystem(replicates=200, solver=solver, random_state=0))
for Ns in (0.0, 3.0):
    system = KimuraDiffusionSystem(x=0.2, Ns=Ns, replicates=2000, solver=SDESolver(dt=0.002), random_state=0)
    frequencies = system.prepare().simulate(horizon=np.arange(13.0)).get_values('alleles.x')[-1]
    expected = 0.2 if Ns == 0 else (1 - np.exp(-Ns * 0.2)) / (1 - np.exp(-Ns))
    assert np.all((frequencies == 0) | (frequencies == 1) | (np.abs(frequencies - 0.5) < 0.5))
    assert abs((frequencies > 0.999).mean() - expected) <= 0.03
    assert ((frequencies > 1e-3) & (frequencies < 1 - 1e-3)).mean() < 0.01
