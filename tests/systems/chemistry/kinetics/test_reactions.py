"""Test the `_reactions` module of `skcomplex.systems.chemistry.kinetics`."""

import numpy as np
import pytest

from skcomplex.core.engine.compile._pass_compiler import PassCompiler
from skcomplex.core.engine.solvers import SDESolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import System
from skcomplex.systems.chemistry.kinetics import (
    ChemicalLangevinEquationSystem,
    ChemicalLangevinNetworkSystem,
    MichaelisMentenSystem,
)
from skcomplex.systems.general.elements import NonnegativeElement
from skcomplex.systems.general.reactions import ReactionInteraction

from .conftest import _run


def test_michaelis_menten_conserves_enzyme_and_substrate():
    """Test that the enzyme reaction conserves the total enzyme and substrate as rate equations and as jumps."""
    for kinetics in ('rate', 'jump'):
        trajectory = _run(MichaelisMentenSystem(kinetics=kinetics, random_state=0), until=20.0, dt=1.0)
        enzyme = trajectory.get_values('E.x') + trajectory.get_values('C.x')
        substrate = trajectory.get_values('S.x') + trajectory.get_values('C.x') + trajectory.get_values('P.x')
        assert np.allclose(enzyme, 100.0)
        assert np.allclose(substrate, 300.0)
        assert trajectory.get_values('P.x')[-1] > 100.0
    assert np.array_equal(trajectory.get_values('P.x'), np.round(trajectory.get_values('P.x')))


def test_michaelis_menten_rejects_unknown_kinetics():
    """Test that kinetics other than rate equations and jumps fail at prepare, naming the system."""
    with pytest.raises(ValidationError, match="kinetics of the system 'enzyme'"):
        MichaelisMentenSystem(kinetics='langevin', label='enzyme').prepare()


def test_chemical_langevin_equation_keeps_both_states():
    """Test that the Schlögl reaction fluctuates around its low or its high state, depending on its start."""
    low = _run(ChemicalLangevinEquationSystem(x=17.0), until=1.0, dt=0.05)
    high = _run(ChemicalLangevinEquationSystem(x=113.0), until=1.0, dt=0.05)
    assert abs(low.get_values('reactor.x').mean() - 17.0) < 10.0
    assert abs(high.get_values('reactor.x').mean() - 113.0) < 25.0
    assert low.get_values('reactor.x').std() > 1.0


@pytest.mark.slow
def test_chemical_langevin_equation_switches_by_noise():
    """Test that the default Schlögl reaction switches between its low and its high state within 200 time units."""
    trajectory = ChemicalLangevinEquationSystem(random_state=0).prepare().simulate(horizon=np.arange(4001) * 0.05)
    late = trajectory.get_values('reactor.x')[trajectory.times > 20]
    assert late.min() < 30.0
    assert late.max() > 90.0


def test_langevin_binding_conserves_difference():
    """Test that `A + B -> C` as a chemical Langevin equation keeps `A - B` while `A` fluctuates."""
    species = [NonnegativeElement('A', x=200.0), NonnegativeElement('B', x=150.0), NonnegativeElement('C')]
    reactants, products = {('A', 'x'): 1, ('B', 'x'): 1}, {('C', 'x'): 1}
    system = System(
        elements=species,
        interactions=[
            ReactionInteraction('binding', reactants=reactants, products=products, k=0.001, mode='langevin'),
        ],
    )
    trajectory = _run(system, 5.0, 0.05, solver=SDESolver(dt=1e-3))
    difference = trajectory.get_values('A.x') - trajectory.get_values('B.x')
    np.testing.assert_allclose(difference, 50.0, rtol=1e-9)
    deterministic = _run(
        System(
            elements=species,
            interactions=[ReactionInteraction('binding', reactants=reactants, products=products, k=0.001)],
        ),
        5.0,
        0.05,
    )
    assert np.max(np.abs(trajectory.get_values('A.x') - deterministic.get_values('A.x'))) > 0.5


def test_reaction_of_unknown_mode_is_rejected():
    """Test that a reaction of an unknown mode raises an error that names it."""
    system = System(
        elements=[NonnegativeElement('A', x=10.0), NonnegativeElement('B', x=10.0), NonnegativeElement('C')],
        interactions=[
            ReactionInteraction(
                'binding',
                reactants={('A', 'x'): 1, ('B', 'x'): 1},
                products={('C', 'x'): 1},
                mode='stochastic',
            ),
        ],
    )
    with pytest.raises(ValidationError, match='binding'):
        PassCompiler().prepare(system).apply()


def test_chemical_langevin_network_conserves_totals():
    """Test that the enzyme network under noise keeps `E + C` and `S + C + P` at every frame."""
    trajectory = ChemicalLangevinNetworkSystem(random_state=0).prepare().simulate(horizon=np.arange(101) * 0.5)
    enzyme = trajectory.get_values('E.x') + trajectory.get_values('C.x')
    substrate = trajectory.get_values('S.x') + trajectory.get_values('C.x') + trajectory.get_values('P.x')
    np.testing.assert_allclose(enzyme, 100.0, rtol=1e-9)
    np.testing.assert_allclose(substrate, 300.0, rtol=1e-9)
    assert np.std(np.diff(trajectory.get_values('C.x'))) > 0


def test_chemical_langevin_equation_holds_its_rates_on_the_channels():
    """Test that the rate constants and the buffered numbers are parameters of the channels, not of the reactor."""
    params = ChemicalLangevinEquationSystem(c1=2e-6, B=1e5).prepare().system_.get_params()
    assert (params['autocatalysis__k'], params['production__B'], params['conversion__k']) == (2e-6, 1e5, 3.5)
    assert 'reactor__c4' not in params
