"""Test the `_linear_programs` module of `skcomplex.engine.viz`."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
import rerun as rr

from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import laplacian, where
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.problems import Frame
from skcomplex.engine.solvers import CoSimulationSolver, RungeKuttaSolver, SplitSolver
from skcomplex.engine.viz import LinearProgramVisual, RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Visual

from ...conftest import _horizon, _lotka_volterra

TOY_VARIABLES = 10
TOY_ROWS = 8
TOY_REACTIONS = {
    'v1': ({'A': -1.0, 'ATP': 1.0, 'B': 1.0}, 0.0, 1000.0),
    'v2': ({'A': -1.0, 'C': 1.0}, 0.0, 1000.0),
    'v3': ({'C': -1.0, 'ATP': 1.0, 'B': 1.0}, 0.0, 1000.0),
    'v4': ({'B': -1.0, 'D': 2.0}, -1000.0, 1000.0),
    'v5': ({'B': -1.0, 'F': 1.0}, 0.0, 1000.0),
    'v6': ({'D': -1.0, 'E': 1.0}, -1000.0, 1000.0),
    'v7': ({'D': -1.0, 'ATP': -1.0, 'G': 1.0}, 0.0, 1000.0),
    'b1': ({'A': 1.0}, 0.0, 1000.0),
    'b2': ({'E': -1.0}, -1000.0, 1000.0),
    'vbio': ({'F': -1.0, 'G': -2.0, 'ATP': -10.0}, 0.0, 1000.0),
}
TOY_FLUXES = {f'v_{name}': 0.0 for name in TOY_REACTIONS}
TOY_BOUNDS = {
    f'{kind}_{name}': value
    for name, (_, lower, upper) in TOY_REACTIONS.items()
    for kind, value in (('lower', lower), ('upper', upper))
}
CULTURE_SOLVER = CoSimulationSolver(sync_dt=0.05, solvers={'culture': RungeKuttaSolver(dt=0.005)})
COLONY_SOLVER = SplitSolver(dt=0.1)
UPTAKE = {'vmax': 10.0, 'km': 0.015}


class MetabolicCellElement(Element):
    """Cell whose values hold the fluxes and the bounds of a metabolic network, drawn as its linear program."""

    _visual: ClassVar[Visual] = ('linear_program', {})


class ColonyCellElement(Element):
    """Cells of a colony whose values hold the fluxes of their network, drawn as an image of their growth flux."""

    _visual = ('image', {'states': ['v_vbio']})


class BiomassElement(Element):
    """Biomass `x` of a culture."""

    def __init__(self, label: str, *, x: object = 0.01, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.x = x


class SubstrateElement(Element):
    """Concentration `c` of the nutrient `A` of a medium."""

    def __init__(self, label: str, *, c: object = 10.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.c = c


def _network_laws(
    s: SimpleNamespace,
    infeasible: str = 'raise',
    threshold: float | None = None,
    cell: str = 'cell',
) -> list[BaseTerm]:
    """Return the balances, the bounds, and the greatest growth of the toy network of Raman's Table 8.2."""
    terms: dict[str, list[Any]] = {}
    laws: list[BaseTerm] = []
    for name, (coefficients, *_) in TOY_REACTIONS.items():
        flux = s.get_value(f'{cell}.v_{name}')
        for metabolite, coefficient in coefficients.items():
            terms.setdefault(metabolite, []).append(coefficient * flux)
        laws += [
            StaticLaw(constraint=flux >= s.get_value(f'{cell}.lower_{name}')),
            StaticLaw(constraint=flux <= s.get_value(f'{cell}.upper_{name}')),
        ]
    balances: list[BaseTerm] = [StaticLaw(constraint=sum(items[1:], items[0]) == 0) for items in terms.values()]
    fluxes = [s.get_value(f'{cell}.v_{name}') for name in TOY_REACTIONS]
    active = None if threshold is None else s.get_value('biomass.x') > threshold
    objective = [-s.get_value(f'{cell}.v_vbio')]
    return [
        *balances,
        *laws,
        StaticLaw(objective=objective, over=fluxes, active=active, objective_params={'infeasible': infeasible}),
    ]


def _culture_laws(s: SimpleNamespace, interval: float, cell: str, biomass: str, substrate: str) -> list[BaseTerm]:
    """Return the uptake of `A`, bounded by Michaelis-Menten and by the medium, and the growth of the biomass."""
    uptake, growth = s.get_value(f'{cell}.v_b1'), s.get_value(f'{cell}.v_vbio')
    amount, mass = s.get_value(f'{substrate}.c'), s.get_value(f'{biomass}.x')
    held = where(amount > 0, amount, 0)
    return [
        StaticLaw(constraint=uptake <= s.get_value('vmax') * held / (s.get_value('km') + held), over=uptake),
        StaticLaw(constraint=uptake <= held / (mass * interval), over=uptake),
        DynamicLaw(target=amount, rate=-uptake * mass * where(amount > 0, 1, 0)),
        DynamicLaw(target=mass, rate=growth * mass),
    ]


def _toy_network() -> System:
    """Return the flux balance of the toy network of Raman, which grows on `A` alone."""
    network = Interaction('fba', laws=_network_laws)
    return System(components=[MetabolicCellElement('cell', states=TOY_FLUXES, constants=TOY_BOUNDS), network])


def _toy_culture() -> System:
    """Return a batch culture of the toy network on `A`, its program and its medium moved by solvers of their own."""
    network = Interaction('network', laws=lambda s: _network_laws(s, 'zero'))
    culture = Interaction(
        'exchange',
        constants=UPTAKE,
        laws=lambda s: _culture_laws(s, 0.05, 'fba/cell', 'culture/biomass', 'culture/glucose'),
    )
    return System(
        components=[
            culture,
            System('fba', components=[MetabolicCellElement('cell', states=TOY_FLUXES, constants=TOY_BOUNDS), network]),
            System('culture', components=[BiomassElement('biomass'), SubstrateElement('glucose')]),
        ],
        solver=CULTURE_SOLVER,
    )


def _toy_colony(shape: tuple[int, int]) -> System:
    """Return a colony of the toy network on a lattice, inoculated in its middle, whose biomass and medium diffuse."""
    space = LatticeSpace(shape, spacing=0.02)
    initial = np.zeros(shape)
    initial[shape[0] // 2, shape[1] // 2] = 0.01
    network = Interaction(
        'fba',
        laws=lambda s: _network_laws(s, 'zero', 0.0, 'cells'),
    )
    culture = Interaction(
        'exchange',
        constants=UPTAKE,
        laws=lambda s: _culture_laws(s, 0.1, 'cells', 'biomass', 'glucose'),
    )
    spread = Interaction(
        'spread',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('biomass.x'), rate=1e-6 * laplacian(s.get_value('biomass.x'))),
            DynamicLaw(target=s.get_value('glucose.c'), rate=1e-2 * laplacian(s.get_value('glucose.c'))),
        ],
    )
    return System(
        components=[
            ColonyCellElement('cells', states=TOY_FLUXES, constants=TOY_BOUNDS, space=space),
            BiomassElement('biomass', x=initial, space=space),
            SubstrateElement('glucose', c=np.full(shape, 10.0), space=space),
            network,
            culture,
            spread,
        ],
        space=space,
        solver=COLONY_SOLVER,
    )


def _prepared(**settings: object) -> tuple[object, LinearProgramVisual]:
    """Return the problem of the toy network and its visual, prepared with a recording."""
    problem = PassCompiler().prepare(_toy_network().prepare()).apply().problem_
    recording = rr.RecordingStream('linear_program')
    visual = LinearProgramVisual(path='cell', recording=recording, **settings)
    return problem, visual.prepare(problem)


def _logged(monkeypatch, visual, problem):
    """Return what one frame of the program logs, by entity path."""
    logged = {}

    def log(self, path, *entries, **options):
        logged.setdefault(path, []).extend(entries)
        del self, options

    monkeypatch.setattr(rr.RecordingStream, 'log', log)
    solved = problem.algebraic(0.0, problem.initial_state, problem.initial_constants)
    visual.apply(Frame(0, 0.0, solved, problem.initial_constants, problem))
    return logged


def test_visual_logs_bars_in_declared_order_and_the_objective(monkeypatch):
    """Test that a frame logs a bar chart of the variables in order, and the objective as a scalar."""
    problem, visual = _prepared()
    logged = _logged(monkeypatch, visual, problem)
    bars = logged['cell/variables'][0]
    values = np.asarray(bars.values.as_arrow_array().to_pylist()[0]['buffer'])
    assert values.size == TOY_VARIABLES
    assert values[-1] == pytest.approx(50)
    assert 'cell/objective' in logged


def test_visual_lays_the_graph_out_with_a_seed(monkeypatch):
    """Test that two visuals with one seed place one node per balance and per variable at the same positions."""
    _, first = _prepared(graph=True, seed=3)
    problem, second = _prepared(graph=True, seed=3)
    assert set(first.positions_) == set(second.positions_)
    assert len(first.positions_) == TOY_VARIABLES + TOY_ROWS
    for name, position in first.positions_.items():
        np.testing.assert_array_equal(position, second.positions_[name])
    logged = _logged(monkeypatch, second, problem)
    assert 'cell/graph' in logged
    strips = logged['cell/flows'][0]
    widths = np.asarray(strips.radii.as_arrow_array().to_pylist(), dtype=float)
    assert len(set(widths.round(6).tolist())) > 1


def test_visual_leaves_the_graph_out_on_request():
    """Test that a visual without a graph holds no positions and two views."""
    _, visual = _prepared(graph=False)
    assert visual.positions_ == {}
    assert len(visual.views_) == 2


def test_visual_rejects_an_element_without_a_program():
    """Test that an element that no program sets raises an error."""
    problem = PassCompiler().prepare(_lotka_volterra().prepare()).apply().problem_
    with pytest.raises(ValidationError, match='no program sets a state of prey'):
        LinearProgramVisual(path='prey', recording=rr.RecordingStream('none')).prepare(problem)


def test_observer_streams_a_batch_culture_to_a_file(tmp_path: Path):
    """Test that a dynamic FBA run saves its recording with the variables and the objective series."""
    observer = RerunObserver('culture', save_path=tmp_path / 'run.rrd', blueprint='default', interval=10)
    trajectory = _toy_culture().prepare().simulate(observers=[observer], horizon=_horizon(1, 0.05))
    assert (tmp_path / 'run.rrd').exists()
    assert observer.logged_frames_ == 3
    objective = trajectory.get_values('fba/cell.objective_0')
    assert -objective[-1] == pytest.approx(0.8321, rel=0.01)


def test_observer_logs_the_growth_of_every_site_as_an_image(tmp_path: Path):
    """Test that a lattice logs its growth variable through the image visual of its group."""
    observer = RerunObserver('colony', save_path=tmp_path / 'colony.rrd', interval=1)
    system = _toy_colony((4, 4)).prepare()
    system.simulate(observers=[observer], horizon=_horizon(0.1, 0.1))
    assert (tmp_path / 'colony.rrd').exists()
