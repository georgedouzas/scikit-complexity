"""
# Flux balance analysis

The steady-state balances of the metabolites and the bounds of the reactions confine the fluxes of a metabolic network,
and growth is the flux that an optimum picks among them. Raman's toy network of Table 8.2 grows on one substrate through
two parallel routes, so the optimum fixes the growth and leaves the split between the routes open.
"""

# %%
# The example builds `FluxBalanceSystem`. The system holds one program under static time, so the run has one frame, and
# the primary view is the bar chart of the fluxes.

import multiprocessing
import sys
import tempfile
import typing
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np

import shared
from shared.biology.metabolism import (
    FluxBalanceInteraction,
    MetabolicCellElement,
    ToyFluxBalanceInteraction,
    flux_variability,
    from_cobra,
    load_network,
    save_network,
)
from shared.biology.metabolism.types import Reaction
from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.experiments import sweep
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

NETWORKS = ('toy', 'ecoli')


OXYGEN_EXCHANGE = 'EX_o2_e'


class FluxBalanceSystem(BaseSystem):
    """Flux balance analysis of a metabolic network.

    It sets the fluxes of the network to maximise growth.

    The steady-state balances of the metabolites and the bounds of the reactions confine the fluxes, and the optimum of
    the growth flux sets them (Raman 2021, Section 8.6). The toy network of Table 8.2 reaches growth 50, set by the
    bound 1000 on `v6`. The E. coli core system needs the extra `biology-metabolism`, and grows at 0.8739 h^-1 on
    glucose with oxygen and at 0.2117 h^-1 without.

    Args:
        network:
            `'toy'` for Raman's toy network or `'ecoli'` for the E. coli core system.

        oxygen:
            The largest oxygen uptake of the E. coli core system.

        parsimonious:
            Whether to minimise the total absolute flux after growth.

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
        ValidationError:
            The network is unknown.

        MissingExtraError:
            The E. coli core system needs the extra, which is not installed.

    References:
        - Raman 2021
        - Orth et al. 2010
    """

    _topics = ('flux balance', 'linear program', 'metabolism', 'static')

    def __init__(
        self,
        *,
        network: str = 'toy',
        oxygen: float = 1000.0,
        parsimonious: bool = False,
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
        self.network = network
        self.oxygen = oxygen
        self.parsimonious = parsimonious

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.network not in NETWORKS:
            error_msg = (
                f'FluxBalanceSystem {self.label!r}: unknown network {self.network!r}. Use one of {", ".join(NETWORKS)}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of flux balance analysis of a metabolic network."""
        if self.network == 'toy':
            network = ToyFluxBalanceInteraction('fba', parsimonious=self.parsimonious)
            cell = MetabolicCellElement('cell', values=network.get_values())
            return System(self.label, elements=[cell], interactions=[network])
        network = load_network('textbook', 'cell', needed_by='flux_balance').set_params(
            parsimonious=self.parsimonious,
        )
        identifier = f'lower_{network._get_identifier(OXYGEN_EXCHANGE)}'
        cell = MetabolicCellElement('cell', values=network.get_values() | {identifier: -float(self.oxygen)})
        return System(self.label, elements=[cell], interactions=[network])


SYSTEM = 'flux_balance'

system = FluxBalanceSystem().prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = system.prepare().simulate(observers=[observer], horizon=0.0)

# %%
# The ranges of the fluxes at the optimum
# ---------------------------------------
# Flux variability should fix `v4` to `v7`, `b1`, `b2`, and growth at the optimum, and leave `v1`, `v2`, and `v3` free
# over the range from 0 to 600, the two routes from `A` to `B`. The parsimonious solution should sit inside every range.

ranges = flux_variability(system).ranges
parsimonious = FluxBalanceSystem(parsimonious=True).prepare().simulate(horizon=0)
fluxes = [float(parsimonious.get_values(f'cell.v_{name}')[0]) for name in ranges.index]
fig, ax = plt.subplots(figsize=(9, 4))
positions = np.arange(len(ranges))
ax.bar(positions, ranges['maximum'] - ranges['minimum'], bottom=ranges['minimum'], width=0.5, label='flux variability')
ax.plot(positions, ranges['minimum'], '_', color='tab:blue', markersize=18)
ax.plot(positions, fluxes, 'o', color='tab:orange', label='parsimonious flux')
ax.set_xticks(positions, ranges.index)
ax.set_ylabel('flux (mmol/gDW/h)')
ax.legend(loc='upper left')
growth = float(trajectory.get_values('cell.v_vbio')[0])
ax.set_title(f'Growth {growth:.0f}: the routes v1, v2, and v3 range over 0 to 600, and the other fluxes are fixed')
fig.tight_layout()
plt.show()

# %%
# Growth against oxygen
# ---------------------
# On the E. coli core system, which needs the extra `biology-metabolism`, a `sweep` over a grid of the oxygen
# uptake bound should give growth 0.2117 h⁻¹ without oxygen, a rise with oxygen, and 0.8739 h⁻¹ once oxygen no longer
# limits.

oxygen = np.linspace(0.0, 25.0, 11)
result = sweep(
    FluxBalanceSystem,
    {'oxygen': oxygen.tolist(), 'network': ['ecoli']},
    scoring={'objective': 'cell.objective_0'},
    horizon=0.0,
)
growth_rates = [-float(np.ravel(value)[-1]) for value in result['score_objective']]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(oxygen, growth_rates, 'o-')
ax.set_xlabel('largest oxygen uptake (mmol/gDW/h)')
ax.set_ylabel('growth (1/h)')
ax.set_title(
    f'Growth rises from {growth_rates[0]:.4f} to {growth_rates[-1]:.4f} 1/h, the plateau above an uptake of 21.8',
)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the shared metabolism and its formats hold.


def _get_growth(network, **values):
    """Return the greatest weighted flux of a network whose cell starts with some values replaced."""
    cell = Element(network.cell, values=network.get_values() | values)
    trajectory = System(elements=[cell], interactions=[network]).prepare().simulate(horizon=0.0)
    return -float(trajectory.get_values(f'{network.cell}.objective_0')[0])


AEROBIC = 0.8739215


ANAEROBIC = 0.2116629


HIDE_EXTRA = """
import sys

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in {'cobra', 'straindesign', 'micom', 'optlang'}:
            raise ImportError(f'{name} is hidden')
        return None

sys.meta_path.insert(0, Blocker())
"""


def _get_system(network, **values):
    """Return the system of a network whose cell starts with some values replaced."""
    return System(elements=[Element(network.cell, values=network.get_values() | values)], interactions=[network])


def _core_system(**values):
    """Return the system of the E.

    coli core system.
    """
    return _get_system(load_network('textbook', 'cell'), **values)


def _objective(system):
    """Return the greatest growth of the only program of a static system."""
    trajectory = system.prepare().simulate(horizon=0.0)
    return -float(trajectory.get_values('cell.objective_0')[0])


def _exit_code_of(code):
    """Return the exit code of a program in a fresh interpreter.

    The process starts while the main module is an empty one, since a fresh interpreter would run the main module, this
    script, again.
    """
    with mock.patch.dict(sys.modules, {'__main__': ModuleType('__main__')}):
        process = multiprocessing.get_context('spawn').Process(target=exec, args=(code,))
        process.start()
    process.join()
    return process.exitcode


check_system(FluxBalanceSystem())

# The default toy network grows at 50, as Raman Eq.
trajectory = FluxBalanceSystem().prepare().simulate(horizon=0)
assert np.allclose(float(trajectory.get_values('cell.v_vbio')[0]), 50, rtol=0, atol=1e-9)
assert np.allclose(float(trajectory.get_values('cell.v_v6')[0]), 1000, rtol=1e-6, atol=1e-12)

# Test the ranges of Raman Eq.
ranges = flux_variability(FluxBalanceSystem().prepare().system_).ranges
expected = {
    'v1': (0, 600),
    'v2': (0, 600),
    'v3': (0, 600),
    'v4': (550, 550),
    'v5': (50, 50),
    'v6': (1000, 1000),
    'v7': (100, 100),
    'b1': (600, 600),
    'b2': (1000, 1000),
}
for name, values in expected.items():
    assert np.allclose(ranges.loc[name].tolist(), values, rtol=0, atol=1e-6), name

# The parsimonious solution reaches the same growth with the smallest total flux.
trajectory = FluxBalanceSystem(parsimonious=True).prepare().simulate(horizon=0)
assert np.allclose(-float(trajectory.get_values('cell.objective_0')[0]), 50, rtol=1e-6, atol=1e-12)
assert np.allclose(float(trajectory.get_values('cell.objective_1')[0]), 3950, rtol=1e-6, atol=1e-12)

# Growth rises from 0.2117 without oxygen and stays at 0.8739 above the uptake of about 21.8.
levels = [0.0, 10.0, 25.0]
scoring = {'objective': 'cell.objective_0'}
result = sweep(FluxBalanceSystem, {'oxygen': levels, 'network': ['ecoli']}, scoring=scoring, horizon=0.0)
growth = [-float(np.ravel(value)[-1]) for value in result['score_objective']]
assert np.allclose(growth[0], 0.2117, rtol=0, atol=1e-4)
assert np.all(np.diff(growth) > 0)
assert np.allclose(growth[-1], 0.8739, rtol=0, atol=1e-4)

# A reaction holds its coefficients, its lower and upper bounds, and its gene rule.
assert typing.get_args(Reaction.__value__) == (Mapping[str, float], float, float, str)

# A rule closes its reaction only when it evaluates to false.
reactions = {
    'in': ({'A': 1.0}, 0.0, 5.0, ''),
    'use': ({'A': -1.0}, 0.0, 1000.0, 'g1 and (g2 or g3)'),
}
network = FluxBalanceInteraction('fba', cell='cell', reactions=reactions, objective={'use': 1.0})
values = [(1.0, 0.0, 1.0, 5.0), (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 1.0, 0.0)]
for first, second, third, expected in values:
    assert np.allclose(_get_growth(network, g_g1=first, g_g2=second, g_g3=third), expected, rtol=1e-6, atol=1e-12)

# A rule with an operator other than `and` and `or` raises an error that names the interaction.
network = FluxBalanceInteraction('fba', cell='cell', reactions={'r': ({'A': 1.0}, 0.0, 1000.0, 'a and not b')})
with expect_error(ValidationError, 'gene rule of fba'):
    _get_growth(network)

# A network with no objective takes any fluxes its balances and bounds allow.
reactions = {'in': ({'A': 1.0}, 2.0, 2.0, ''), 'use': ({'A': -1.0}, 0.0, 1000.0, '')}
network = FluxBalanceInteraction('fba', cell='cell', reactions=reactions)
cell = Element('cell', values=network.get_values())
trajectory = System(elements=[cell], interactions=[network]).prepare().simulate(horizon=0.0)
assert np.allclose(float(trajectory.get_values('cell.v_use')[0]), 2.0, rtol=1e-6, atol=1e-12)

# A parsimonious network takes the shorter of two routes of equal growth.
reactions = {
    'in': ({'A': 1.0}, 0.0, 4.0, ''),
    'short': ({'A': -1.0, 'B': 1.0}, 0.0, 1000.0, ''),
    'first': ({'A': -1.0, 'C': 1.0}, 0.0, 1000.0, ''),
    'second': ({'C': -1.0, 'B': 1.0}, 0.0, 1000.0, ''),
    'grow': ({'B': -1.0}, 0.0, 1000.0, ''),
}
network = FluxBalanceInteraction('fba', reactions=reactions, objective={'grow': 1.0}, parsimonious=True)
cell = Element('cell', values=network.get_values())
trajectory = System(elements=[cell], interactions=[network]).prepare().simulate(horizon=0.0)
assert np.allclose(float(trajectory.get_values('cell.v_short')[0]), 4.0, rtol=1e-6, atol=1e-12)
assert np.allclose(float(trajectory.get_values('cell.v_first')[0]), 0.0, rtol=1e-6, atol=1e-12)
assert np.allclose(float(trajectory.get_values('cell.objective_1')[0]), 12.0, rtol=1e-6, atol=1e-12)

# Test the toy and core networks against the values recorded before they moved to declared states.
trajectory = FluxBalanceSystem().prepare().simulate(horizon=0.0)
assert np.allclose(float(trajectory.get_values('cell.v_vbio')[0]), 50.0, rtol=1e-9, atol=0)

# A reaction with crossed bounds or of a bad shape raises an error naming the network and the key.
for reaction, match in [
    (({'A': 1.0}, 2.0, 1.0, ''), "reaction 'r' of the reactions of 'fba' has the lower bound 2.0 above"),
    (({'A': 1.0}, 0.0, 1.0), r"reaction 'r' of the reactions of 'fba' is .* tuple \(coefficients, lower"),
    ((('A', 1.0), 0.0, 1.0, ''), "reaction 'r' of the reactions of 'fba' needs a mapping of coefficients"),
]:
    with expect_error(ValidationError, match):
        FluxBalanceInteraction('fba', reactions={'r': reaction}).prepare()

# A reaction tuple gives its bounds and the switches of the genes of its rule to the cell.
network = FluxBalanceInteraction('fba', reactions={'r': ({'A': -1.0}, -2.0, 3.0, 'g1 or g2')})
assert network.get_values() == {'v_r': 0.0, 'lower_r': -2.0, 'upper_r': 3.0, 'g_g1': 1.0, 'g_g2': 1.0}

# Test the aerobic and anaerobic growth of the bundled E.
assert np.allclose(_objective(_core_system()), AEROBIC, rtol=0, atol=1e-4)
assert np.allclose(_objective(_core_system(lower_EX_o2_e=0.0)), ANAEROBIC, rtol=0, atol=1e-4)

# A network written to a file and read back has the same matrix, bounds, rules, and optimum.
for suffix in ['xml', 'json']:
    with tempfile.TemporaryDirectory() as folder:
        tmp_path = Path(folder)
        original = load_network('textbook', 'cell')
        path = tmp_path / f'network.{suffix}'
        save_network(original, path)
        copy = load_network(path, 'cell')
        assert set(copy.reactions) == set(original.reactions)
        for name, (coefficients, lower, upper, rule) in original.reactions.items():
            other_coefficients, other_lower, other_upper, other_rule = copy.reactions[name]
            assert (other_lower, other_upper) == (lower, upper)
            assert set(other_rule.replace('(', '').replace(')', '').split()) == set(
                rule.replace('(', '').replace(')', '').split(),
            )
            for metabolite, value in coefficients.items():
                assert np.allclose(other_coefficients[metabolite], value, rtol=1e-6, atol=1e-12)
        optimum = _objective(_get_system(copy))
        assert np.allclose(optimum, AEROBIC, rtol=0, atol=1e-6)

# A path whose suffix names no format raises an error.
with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    with expect_error(ValidationError, r'\.csv'):
        save_network(load_network('textbook', 'cell'), tmp_path / 'network.csv')

# An object that is not a COBRApy model raises an error.
with expect_error(ValidationError, r'cobra\.Model'):
    from_cobra(object())

# A BiGG identifier downloads a system of Mycobacterium tuberculosis.
assert len(load_network('iNJ661', 'cell').reactions) == 1025

# The systems import and list without the extra, and that the toy network runs.
code = HIDE_EXTRA + (
    f'sys.path.insert(0, {str(Path(shared.__file__).parent.parent)!r})\n'
    'from shared.biology.metabolism import MetabolicCellElement, ToyFluxBalanceInteraction\n'
    'from skcomplex.core.systems import System\n'
    "network = ToyFluxBalanceInteraction('fba')\n"
    "cell = MetabolicCellElement('cell', values=network.get_values())\n"
    'trajectory = System(elements=[cell], interactions=[network]).prepare().simulate(horizon=0.0)\n'
    "assert abs(float(trajectory.get_values('cell.v_vbio')[0]) - 50) < 1e-9\n"
    "assert not {'cobra', 'straindesign', 'micom'} & set(sys.modules)\n"
)
assert _exit_code_of(code) == 0

# Reading a network in a process that has already run GAP does not crash it.
code = (
    'import sys\n'
    f'sys.path.insert(0, {str(Path(shared.__file__).parent.parent)!r})\n'
    'from sage.all__sagemath_gap import libgap\n'
    "free = libgap.FreeGroup(['a', 'b'])\n"
    'generators = list(free.GeneratorsOfGroup())\n'
    'assert len({str(x * y) for x in generators for y in generators}) == 4\n'
    'from shared.biology.metabolism import load_network\n'
    "assert load_network('textbook') is not None\n"
)
assert _exit_code_of(code) == 0
