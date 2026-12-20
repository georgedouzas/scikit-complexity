"""
# Elementary flux modes

Every steady-state flux of a metabolic network is a non-negative combination of its elementary modes, the pathways that
no smaller pathway can replace. Raman's toy network has two, and they differ only in the route from `A` to `B`, so both
have one yield, and the same bound limits the growth whichever of them carries the flux.
"""

# %%
# The example builds `ElementaryFluxModesSystem`, and its modes come exactly from the steady-state cone of its program.
# The primary view is the bar chart of the optimum.

import time
from collections.abc import Mapping, Sequence
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

from shared.biology.metabolism import (
    FluxBalanceInteraction,
    MetabolicCellElement,
    ToyFluxBalanceInteraction,
    community_growth,
    load_network,
)
from shared.checks import check_system, expect_error
from skcomplex.core.analysis import elementary_modes
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import EnumerationLimitError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class ElementaryFluxModesSystem(BaseSystem):
    """The toy network of Raman whose steady-state cone `elementary_modes` enumerates.

    Every steady-state flux of the network is a non-negative combination of the elementary modes of its cone (Raman
    2021, Section 9.8). The toy network has two modes, through `v1` and through `v2` and `v3`, both with growth yield
    `1/12` on `A`, so the bound 1000 on `v6` limits the growth to 50 whichever route carries the flux.

    Args:
        knockouts:
            The reactions to fix at zero.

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
        - Raman 2021
        - Schuster and Hilgetag 1994
        - Schilling et al. 2000
        - Gagneur and Klamt 2004
    """

    _topics = ('elementary flux modes', 'extreme pathways', 'linear program', 'metabolism', 'static')

    def __init__(
        self,
        *,
        knockouts: Sequence[str] = (),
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
        self.knockouts = knockouts

    def _build_system(self) -> System:
        """Return the system of the toy network of Raman."""
        closed = {f'{bound}_{name}': 0.0 for name in self.knockouts for bound in ('lower', 'upper')}
        network = ToyFluxBalanceInteraction('fba')
        cell = MetabolicCellElement('cell', values=network.get_values() | closed)
        return System(self.label, elements=[cell], interactions=[network])


SYSTEM = 'elementary_flux_modes'

system = ElementaryFluxModesSystem().prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=0.0)

# %%
# The modes and the optimum
# -------------------------
# Normalised to the uptake `b1`, both modes should have the growth yield 1/12. The FBA optimum should be their
# non-negative combination, with no residual, so its growth of 50 is the bound 1000 on `v6` over the ratio 20.

analysis = elementary_modes(system, scale_to='cell.v_b1', sort='cell.v_vbio')
modes = np.asarray(analysis.modes, dtype=float)
names = [label.rpartition('v_')[2] for label in analysis.labels]
optimum = np.array([float(trajectory.get_values(f'cell.v_{name}')[0]) for name in names])
weights, residual = nnls(modes.T, optimum)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
image = axes[0].imshow(modes.T, cmap='viridis')
axes[0].set_yticks(np.arange(len(names)), names)
axes[0].set_xticks(np.arange(modes.shape[0]), [f'mode {index + 1}' for index in range(modes.shape[0])])
fig.colorbar(image, ax=axes[0], label='flux per unit of b1')
axes[1].bar(np.arange(len(names)) - 0.2, optimum, width=0.4, label='FBA optimum')
axes[1].bar(np.arange(len(names)) + 0.2, weights @ modes, width=0.4, label='combination of modes')
axes[1].set_xticks(np.arange(len(names)), names, rotation=45)
axes[1].legend()
yields = modes[:, names.index('vbio')]
fig.suptitle(
    f'{modes.shape[0]} modes of yield {yields[0]:.4f}; the optimum is their combination, residual {residual:.1e}',
)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, its elementary flux modes are those of the network, and the
# shared community growth holds.


def _analysed(system):
    """Return the elementary modes of a system, normalised to the uptake."""
    return elementary_modes(system, scale_to='cell.v_b1')


def _genome_scale_system():
    """Return the E. coli core system of the textbook network."""
    network = load_network('textbook', 'cell')
    return System(elements=[Element('cell', values=network.get_values())], interactions=[network])


def _column(analysis, name):
    """Return the column of a flux of the modes."""
    return analysis.modes[:, list(analysis.labels).index(f'cell.v_{name}')]


AEROBIC = 0.8739215


def _get_community(networks):
    """Return the system of some networks, each with its cell."""
    cells = [Element(network.cell, values=network.get_values()) for network in networks]
    return System(elements=cells, interactions=networks)


def _get_members(reactions):
    """Return the system of two members with the same reactions, which grow by `grow`."""
    return _get_community(
        [
            FluxBalanceInteraction(f'fba_{name}', cell=name, reactions=reactions, objective={'grow': 1.0})
            for name in ('one', 'two')
        ],
    )


def _get_core_members():
    """Return the system of two members of the E.

    coli core system.
    """
    return _get_community([load_network('textbook', name, label=f'fba_{name}') for name in ('first', 'second')])


check_system(ElementaryFluxModesSystem())

# Test the 2 modes of yield 1/12, and that the optimum of growth 50 is their non-negative combination.
analysis = _analysed(ElementaryFluxModesSystem().prepare().system_)
assert analysis.modes.shape[0] == 2
assert set(_column(analysis, 'vbio')) == {Fraction(1, 12)}
assert set(_column(analysis, 'v6') / _column(analysis, 'vbio')) == {Fraction(20)}
names = [item.rpartition('v_')[2] for item in analysis.labels]
values = dict(
    zip(
        ('v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'b1', 'b2', 'vbio'),
        (600, 0, 0, 550, 50, 1000, 100, 600, 1000, 50),
        strict=True,
    ),
)
optimum = np.array([values[name] for name in names], dtype=float)
_, residual = nnls(np.asarray(analysis.modes, dtype=float).T, optimum)
assert residual < 1e-9

# With `v1` closed one mode remains, through `v2` and `v3`, with the same yield.
analysis = _analysed(ElementaryFluxModesSystem(knockouts=('v1',)).prepare().system_)
assert analysis.modes.shape[0] == 1
assert _column(analysis, 'v2')[0] == Fraction(1)
assert _column(analysis, 'v3')[0] == Fraction(1)
assert _column(analysis, 'vbio')[0] == Fraction(1, 12)

# The modes of the E. coli core system raise the limit error at a limit of 5 s.
with expect_error(EnumerationLimitError, 'variables'):
    elementary_modes(_genome_scale_system(), timeout=5.0)

# The modes of the E. coli core system raise the limit error within 6 s on an idle machine.
system = _genome_scale_system()
start = time.perf_counter()
with expect_error(EnumerationLimitError, 'variables'):
    elementary_modes(system, timeout=5.0)
assert time.perf_counter() - start < 20.0

# Identical members share the common rate 0.8739 with abundances that sum to 1.
analysis = community_growth(_get_core_members(), medium={'EX_glc__D_e': -20.0})
assert np.allclose(analysis.growth, AEROBIC, rtol=0, atol=1e-4)
assert np.allclose(sum(analysis.abundances.values()), 1.0, rtol=1e-6, atol=1e-12)

# Test a rate that failed at the boundary of the bisection, and one that a limit of 10 would clip.
for rate in [7.0, 50.0]:
    reactions = {'EX_a': ({'a': 1.0}, 0.0, rate, ''), 'grow': ({'a': -1.0}, 0.0, 1000.0, '')}
    analysis = community_growth(_get_members(reactions))
    assert np.allclose(analysis.growth, rate, rtol=1e-6, atol=0)
    assert np.allclose(sum(analysis.abundances.values()), 1.0, rtol=1e-6, atol=1e-12)

# The cooperative trade-off at fraction 1 reaches the optimum of the community.
analysis = community_growth(_get_core_members(), kind='tradeoff', fraction=1.0)
assert np.allclose(analysis.growth, AEROBIC, rtol=0, atol=1e-5)
assert set(analysis.members) == {'first', 'second'}

# Test the common rate against the value recorded before the element moved to declared states.
reactions = {'EX_a': ({'a': 1.0}, 0.0, 7.0, ''), 'grow': ({'a': -1.0}, 0.0, 1000.0, '')}
analysis = community_growth(_get_members(reactions))
assert np.allclose(analysis.growth, 6.99999975040555, rtol=1e-9, atol=0)
