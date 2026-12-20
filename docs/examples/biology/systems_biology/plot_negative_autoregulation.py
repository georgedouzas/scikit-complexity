"""
# Negative autoregulation

A gene whose mRNA lives briefly makes its protein in bursts of about ten molecules, so the protein count jumps up
and decays in a jagged sawtooth. When the protein also represses its own gene, the count stays lower and fluctuates
less.
"""

# %%
# The system runs as a jump process of single transcriptions, translations, and decays. The observer saves every frame
# with the default blueprint, whose primary view is the time series of the mRNA and protein counts.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.systems_biology_genes import GeneElement, RepressilatorSystem
from shared.checks import check_system
from skcomplex.core.analysis import distribution
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class NegativeAutoregulationSystem(BaseSystem):
    """A gene that represses its own transcription and makes its protein in bursts.

    Every mRNA molecule yields on average `b / delta` proteins before it decays, so with fast mRNA decay the protein
    arrives in geometric bursts and its count fluctuates far more than a Poisson count. Negative feedback lowers the
    mean and the noise. A very large `K` removes the feedback. The system has the counts `gene.m` and `gene.p`.

    Args:
        p:
            The initial protein count, with no mRNA.

        alpha:
            The transcription rate without repressor.

        K:
            The protein count at half repression.

        n:
            The Hill coefficient of repression.

        b:
            The translation rate per mRNA molecule.

        beta:
            The decay rate of the protein.

        delta:
            The decay rate of mRNA.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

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
        - Thattai and van Oudenaarden 2001
        - Becskei and Serrano 2000
        - arXiv:1608.06582
    """

    _topics = ('gene regulation', 'noise', 'bursts', 'jump process')

    def __init__(
        self,
        *,
        p: float = 0.0,
        alpha: float = 2.0,
        K: float = 50.0,
        n: float = 1.0,
        b: float = 10.0,
        beta: float = 0.1,
        delta: float = 1.0,
        mode: str = 'jump',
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
        self.p = p
        self.alpha = alpha
        self.K = K
        self.n = n
        self.b = b
        self.beta = beta
        self.delta = delta
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of a gene that represses its own transcription.

        The gene makes its protein in bursts.
        """
        mode = self.mode
        feedback = RepressilatorSystem._get_repress(
            'autoregulation',
            'gene',
            'gene',
            {'alpha': self.alpha, 'alpha0': 0.0, 'K': self.K, 'n': self.n},
            mode,
        )
        expression = RepressilatorSystem._get_express('gene', self.b, self.beta, self.delta, mode)
        return System(
            self.label,
            elements=[GeneElement('gene', p=self.p)],
            interactions=[feedback, *expression],
        )


SYSTEM = 'negative_autoregulation'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NegativeAutoregulationSystem()
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# Feedback reduces the noise
# --------------------------
# Bursty expression makes the Fano factor, the variance over the mean, about `1 + b / delta = 11` without feedback,
# far above the 1 of a Poisson count. With feedback both the mean and the Fano factor of the protein should drop.

fig, ax = plt.subplots(figsize=(8, 4))
for label, K in [('with feedback', 50.0), ('without feedback', 1e9)]:
    trajectory = NegativeAutoregulationSystem(K=K).set_params(random_state=1).prepare().simulate(horizon=1000)
    protein = trajectory.get_values('gene.p')[trajectory.times > 100]
    fano = distribution(protein, kind='dispersion-index').index[0]
    ax.plot(
        trajectory.times,
        trajectory.get_values('gene.p'),
        label=f'{label}: mean {protein.mean():.0f}, Fano {fano:.1f}',
    )
ax.set_xlabel('time')
ax.set_ylabel('protein count')
ax.set_title('Negative autoregulation lowers the mean and the noise')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and feedback lowers the mean of a bursty protein.

check_system(NegativeAutoregulationSystem())

# Bursts make the protein noise super-Poissonian and that feedback lowers the mean.
statistics = []
for K in (10.0, 1e9):
    trajectory = (
        NegativeAutoregulationSystem(K=K).set_params(random_state=0).prepare().simulate(horizon=np.arange(401.0))
    )
    protein = trajectory.get_values('gene.p')[trajectory.times > 100]
    statistics.append((protein.mean(), protein.var() / protein.mean()))
(regulated_mean, regulated_fano), (free_mean, free_fano) = statistics
assert regulated_mean < 0.7 * free_mean
assert free_fano > 3
assert regulated_fano > 1
