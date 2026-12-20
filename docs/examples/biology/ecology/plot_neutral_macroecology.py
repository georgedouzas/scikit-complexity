"""
# Neutral macroecology

A hundred species, all alike, are born, die, and immigrate at random. Although no species is better than another,
their abundances spread out from the same start into a broad distribution, a few common species and many rare ones,
as in the abundances of tropical trees.
"""

# %%
# The example builds `NeutralMacroecologySystem` with a hundred species of ten individuals each. The observer saves
# every frame with the default blueprint, whose primary view is the time series of the abundances.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN
from scipy.stats import nbinom

from shared.biology.populations import NeutralBirthInteraction, NeutralDeathInteraction
from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class NeutralSpeciesElement(Element):
    """Species of neutral theory, a compartment of `x` individuals.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The initial number of individuals.

        n_members:
            The number of species, or `None` for one.

        space:
            The space with one species per site, or `None` for none.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | npt.ArrayLike, NN] = 10.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class NeutralMacroecologySystem(BaseSystem):
    """Many species under neutral birth, death, and immigration.

    Their abundances follow a gamma-like law.

    Without emigration, `d0 = 0`, the abundances settle on the negative binomial distribution of mean `b0 / (d1 - b1)`,
    the discrete form of the gamma distribution that the Fokker-Planck equation of macroecology predicts and that fits
    the abundances of tropical trees. The system has the abundances `species.x`.

    Args:
        species:
            The number of species.

        n:
            The initial number of individuals of every species.

        b0:
            The rate of immigration or speciation.

        b1:
            The per capita birth rate.

        d0:
            The rate of emigration or extinction.

        d1:
            The per capita death rate, above `b1`.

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
        - Hubbell 2001
        - Volkov et al. 2003
        - Gros 2015
    """

    _topics = ('macroecology', 'neutral theory', 'jump process', 'species abundance')

    def __init__(
        self,
        *,
        species: int = 100,
        n: float = 10.0,
        b0: float = 1.0,
        b1: float = 0.9,
        d0: float = 0.0,
        d1: float = 1.0,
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
        self.species = species
        self.n = n
        self.b0 = b0
        self.b1 = b1
        self.d0 = d0
        self.d1 = d1

    def _build_system(self) -> System:
        """Return the system of many species under neutral birth."""
        return System(
            self.label,
            elements=[NeutralSpeciesElement('species', x=self.n, n_members=self.species)],
            interactions=[
                NeutralBirthInteraction('birth', target='species', b0=self.b0, b1=self.b1),
                NeutralDeathInteraction('death', target='species', d0=self.d0, d1=self.d1),
            ],
        )


SYSTEM = 'neutral_macroecology'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NeutralMacroecologySystem(species=100, n=10.0, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(101), observers=[observer])
)

# %%
# The negative binomial law
# -------------------------
# Without emigration the abundances settle on the negative binomial distribution with `b0 / b1` as its shape and
# `b1 / d1` as its success ratio, of mean `b0 / (d1 - b1) = 10`. Pooling the abundances of the last half of the run,
# the histogram should follow it.

abundances = trajectory.get_values('species.x')[50:].ravel()
b0, b1, d1 = 1.0, 0.9, 1.0
counts = np.arange(abundances.max() + 1)
law = nbinom.pmf(counts, b0 / b1, 1 - b1 / d1)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(abundances, bins=np.arange(abundances.max() + 2) - 0.5, density=True, alpha=0.6, label='simulated')
ax.plot(counts, law, color='black', label='negative binomial')
ax.set_xlim(0, 60)
ax.set_xlabel('abundance of a species')
ax.set_ylabel('probability')
ax.set_title(f'Mean abundance {abundances.mean():.1f}, predicted {b0 / (d1 - b1):.0f}')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the abundances settle at their mean, and neutral births and
# deaths keep whole counts.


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


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


check_system(NeutralMacroecologySystem(species=100, n=10.0, random_state=0))

# Check that neutral birth, death, and immigration settle at the mean abundance `b0 / (d1 - b1)`.
trajectory = _run_until(NeutralMacroecologySystem(species=50), 60, dt=10.0, random_state=0)
np.testing.assert_allclose(trajectory.get_values('species.x')[-3:].mean(), 10, rtol=0.2, atol=0.0)

# Check that births and deaths keep integer counts that stay at zero or above.
system = System(
    elements=[Element('species', values={'x': 5.0}, n_members=10)],
    interactions=[
        NeutralBirthInteraction('birth', target='species', b0=0.5, b1=0.9),
        NeutralDeathInteraction('death', target='species', d0=0.1, d1=1.0),
    ],
    random_state=0,
)
counts = system.prepare().simulate(horizon=np.arange(11.0)).get_values('species.x')
assert np.array_equal(counts, np.round(counts))
assert counts.min() >= 0

# Check that deaths without births leave no individual after a long run.
system = System(
    elements=[Element('species', values={'x': 3.0})],
    interactions=[NeutralDeathInteraction('death', target='species', d0=1.0, d1=1.0)],
    random_state=0,
)
assert system.prepare().simulate(horizon=50.0).get_values('species.x')[-1] == 0
assert '\nReferences:\n' in str(NeutralMacroecologySystem.__doc__)
