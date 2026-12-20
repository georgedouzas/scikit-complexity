"""
# Metabolic perturbations

A gene that is off closes the reactions whose rules need it. Most genes of E. coli core can go, since other routes take
over, but a few are essential. After a knock-out, the regulation of a real cell need not reach the new optimum at once,
and MoMA and ROOM predict the adjusted fluxes from the wild-type solution.
"""

# %%
# The example builds `MetabolicPerturbationsSystem` with the `pgi` gene knocked out, which needs the extra
# `biology-metabolism`. The primary view is the bar chart of the fluxes of the one frame.

import importlib
import sys
from collections.abc import Mapping, Sequence
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.metabolism import (
    FluxBalanceInteraction,
    MetabolicCellElement,
    cobra_measures,
    flux_variability,
    load_network,
    production_scan,
    strain_design,
    to_cobra,
)
from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.problems import RunState
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import MissingExtraError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class MetabolicPerturbationsSystem(BaseSystem):
    """The E. coli core system with some genes knocked out.

    It needs the extra `biology-metabolism`.

    A gene that is off closes the reactions whose rules need it (Raman 2021, Section 9.1). `cobra_measures` scans the
    deletions and adjusts the fluxes by MoMA and ROOM, `strain_design` finds OptKnock designs, and
    `production_scan` scans fluxes with an enforced product.

    Args:
        genes:
            The names of the genes to knock out.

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

    Raises:
        MissingExtraError:
            The extra is not installed.

    References:
        - Raman 2021
        - Segre et al. 2002
        - Shlomi et al. 2005
        - Burgard et al. 2003
    """

    _topics = ('flux balance', 'gene knock-out', 'linear program', 'metabolism', 'static')
    _extras = ('biology-metabolism',)

    def __init__(
        self,
        *,
        genes: Sequence[str] = (),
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
        self.genes = genes

    def _build_system(self) -> System:
        """Return the system of the E.

        coli core system with some genes knocked out.
        """
        network = load_network('textbook', 'cell', needed_by='metabolic_perturbations')
        knocked = {network.get_gene_name(gene): 0.0 for gene in self.genes}
        cell = MetabolicCellElement('cell', values=network.get_values() | knocked)
        return System(self.label, elements=[cell], interactions=[network])


SYSTEM = 'metabolic_perturbations'
GROWTH = 'cell.v_Biomass_Ecoli_core'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
knocked_out = MetabolicPerturbationsSystem(genes=('b4025',)).prepare().simulate(horizon=0, observers=[observer])

# %%
# Single deletions
# ----------------
# Deleting every gene in turn should leave most of the growth, and exactly 7 genes should stop it.

wild_type = MetabolicPerturbationsSystem().prepare().system_
deletions = cobra_measures(wild_type, kind='deletions').growth
essential = int((deletions < 1e-6).sum())
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(np.sort(deletions.to_numpy())[::-1], '.')
ax.set_xlabel('gene, by the growth without it')
ax.set_ylabel('growth (1/h)')
ax.set_title(f'{essential} of {deletions.size} genes are essential in E. coli core')
fig.tight_layout()
plt.show()

# %%
# Adjustment after the knock-out of pgi
# -------------------------------------
# FBA should give the new optimum, and MoMA, a quadratic program, and ROOM, a mixed-integer one, which both stay close
# to the wild type, should give positive growth below it.

optimum = float(knocked_out.get_values(GROWTH)[0])
moma = cobra_measures(wild_type, kind='moma', knockouts=('b4025',)).growth
room = cobra_measures(wild_type, kind='room', knockouts=('b4025',)).growth
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(['FBA', 'MoMA', 'ROOM'], [optimum, moma, room])
ax.set_ylabel('growth (1/h)')
ax.set_title(f'After pgi: FBA {optimum:.4f}, MoMA {moma:.4f}, and ROOM {room:.4f} 1/h')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the perturbations change the growth as the measures predict,
# and the shared analyses of metabolism hold.

GROWTH = 'Biomass_Ecoli_core'


AEROBIC = 0.8739215


def _get_system(network, **values):
    """Return the system of a network whose cell starts with some values replaced."""
    cell = Element(network.cell, values=network.get_values() | values)
    return System(elements=[cell], interactions=[network])


def _core_system(parsimonious=False, **values):
    """Return the system of the E.

    coli core system.
    """
    return _get_system(load_network('textbook', 'cell').set_params(parsimonious=parsimonious), **values)


def _objective(system):
    """Return the greatest growth of the only program of a static system."""
    trajectory = system.prepare().simulate(horizon=0.0)
    return -float(trajectory.get_values('cell.objective_0')[0])


check_system(MetabolicPerturbationsSystem())

# Knocking out `gapA` leaves no growth.
trajectory = MetabolicPerturbationsSystem(genes=('b1779',)).prepare().simulate(horizon=0)
assert np.allclose(float(trajectory.get_values('cell.objective_0')[0]), 0.0, rtol=0, atol=1e-6)

# Deleting every gene in turn leaves exactly 7 with growth below 1e-6.
growth = cobra_measures(MetabolicPerturbationsSystem().prepare().system_, kind='deletions').growth
assert int((growth < 1e-6).sum()) == 7

# Flux variability at the optimum fixes the biomass flux at both ends.
ranges = cobra_measures(_core_system(), kind='variability').ranges
assert np.allclose(ranges.loc[GROWTH].tolist(), [AEROBIC, AEROBIC], rtol=0, atol=1e-4)

# COBRApy and the core agree on growth and on the parsimonious total flux.
system = _core_system(parsimonious=True)
problem = system.prepare().simulate(horizon=0.0).problem
solved = problem.programs[0].apply(RunState(0.0, problem.initial_state, problem.initial_parameters)).values_
reconstruction = to_cobra(system.interactions[0], system.elements[0])
growth = -problem.states.read(solved, 'cell.objective_0')
assert np.allclose(growth, reconstruction.slim_optimize(), rtol=0, atol=1e-7)
total = cobra_measures(system, kind='parsimonious').total
assert np.allclose(problem.states.read(solved, 'cell.objective_1'), total, rtol=0, atol=1e-6)

# Deleting every gene in turn leaves 7 with no growth.
growth = cobra_measures(_core_system(), kind='deletions').growth
assert int((growth < 1e-6).sum()) == 7
assert growth['b1779'] < 1e-6

# MoMA and ROOM after `pgi` give positive growth below the FBA of the knock-out.
for kind, linear in [('moma', True), ('moma', False), ('room', True)]:
    knocked = _core_system(g_b4025=0.0)
    optimum = _objective(knocked)
    assert np.allclose(optimum, 0.8632, rtol=0, atol=1e-3)
    analysis = cobra_measures(_core_system(), kind=kind, knockouts=('b4025',), linear=linear)
    assert 0 < analysis.growth < optimum

# Double deletions of reactions find lethal pairs, neither lethal alone.
pairs = cobra_measures(_core_system(), kind='synthetic-lethals', target='reaction').pairs
assert pairs
assert ('ENO', 'PGK') not in pairs

# OptKnock finds a design that secretes at least 9 succinate at maximal growth, unlike the wild type.
designs = strain_design(
    _core_system(),
    kind='optknock',
    product='EX_succ_e',
    constraints=f'{GROWTH} >= 0.1',
    interventions=3,
).designs
assert designs
reconstruction = to_cobra(load_network('textbook', 'cell'))
cobra = importlib.import_module('cobra')
wild = cobra.flux_analysis.flux_variability_analysis(
    reconstruction,
    ['EX_succ_e'],
    fraction_of_optimum=1.0,
    processes=1,
)
assert np.allclose(wild.loc['EX_succ_e', 'minimum'], 0.0, rtol=0, atol=1e-6)
with reconstruction:
    for name in designs[0]:
        reconstruction.reactions.get_by_id(name).knock_out()
    secreted = cobra.flux_analysis.flux_variability_analysis(
        reconstruction,
        ['EX_succ_e'],
        fraction_of_optimum=1.0,
        processes=1,
    )
assert secreted.loc['EX_succ_e', 'minimum'] >= 9

# Scanning the succinate exchange in 10 steps reports rising fluxes while growth falls.
analysis = production_scan(_core_system(), target='EX_succ_e', steps=10)
assert analysis.reactions
amounts = analysis.fluxes.loc[analysis.reactions].abs().to_numpy()
assert np.all(np.diff(amounts, axis=1) > 0)
assert np.allclose(analysis.objectives[0], AEROBIC, rtol=0, atol=1e-6)
assert np.all(np.diff(analysis.objectives) < 0)

# Test the ranges of a small network with two parallel routes.
reactions = {
    'in': ({'A': 1.0}, 0.0, 4.0, ''),
    'one': ({'A': -1.0}, 0.0, 1000.0, ''),
    'two': ({'A': -1.0}, 0.0, 1000.0, ''),
}
system = _get_system(FluxBalanceInteraction('fba', cell='net', reactions=reactions, objective={'in': 1.0}))
ranges = flux_variability(system).ranges
assert ranges.loc['one'].tolist() == [0.0, 4.0]
assert ranges.loc['in'].tolist() == [4.0, 4.0]

# A function that needs the hidden extra raises an error that names the command.
with (
    mock.patch.dict(sys.modules, {'cobra': None}),
    expect_error(
        MissingExtraError,
        r"cobra_measures.*pip install 'scikit-complexity\[biology-metabolism\]'",
    ),
):
    cobra_measures(None, kind='variability')

# The other kinds of strain design return their designs as sets of reaction names.
for kind, settings in [
    ('robustknock', {'product': 'EX_succ_e', 'constraints': f'{GROWTH} >= 0.1'}),
    ('optcouple', {'product': 'EX_succ_e', 'constraints': f'{GROWTH} >= 0.1'}),
    ('mcs', {'constraints': f'{GROWTH} >= 0.1'}),
]:
    analysis = strain_design(_core_system(), kind=kind, interventions=2, **settings)
    assert all(isinstance(design, set) for design in analysis.designs)
    names = set(_core_system().interactions[0].reactions)
    assert all(design <= names for design in analysis.designs)

# An objective of two reactions is kept as a whole, as Raman Eq.
reactions = {
    'in': ({'A': 1.0}, 0.0, 4.0, ''),
    'one': ({'A': -1.0}, 0.0, 1000.0, ''),
    'two': ({'A': -1.0}, 0.0, 1000.0, ''),
}
network = FluxBalanceInteraction('fba', cell='net', reactions=reactions, objective={'one': 1.0, 'two': 1.0})
analysis = flux_variability(_get_system(network))
assert np.allclose(analysis.optimum, 4.0, rtol=1e-6, atol=1e-12)
assert np.allclose(analysis.ranges.loc['in'].tolist(), [4.0, 4.0], rtol=1e-6, atol=1e-12)
assert np.allclose(analysis.ranges.loc['one'].tolist(), [0.0, 4.0], rtol=1e-6, atol=1e-12)
assert np.allclose(analysis.ranges.loc['two'].tolist(), [0.0, 4.0], rtol=1e-6, atol=1e-12)

# The knock-out of `pgi` keeps the growth recorded before the networks moved to declared states.
knocked = MetabolicPerturbationsSystem(genes=('b4025',)).prepare().simulate(horizon=0.0)
assert np.allclose(-float(knocked.get_values('cell.objective_0')[0]), 0.8631595522084183, rtol=1e-9, atol=0)
