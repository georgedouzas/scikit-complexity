"""Test the `_operator_lowering` module of `skcomplex.core.engine.problems`."""

import importlib
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Annotated, Any

import networkx as nx
import numpy as np
import numpy.typing as npt
import pytest
from sage.all__sagemath_symbolics import CC, SR, var

from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import local_operator
from skcomplex.core.engine._utils import symbol
from skcomplex.core.engine.compile._operator_compiler import OperatorCompiler
from skcomplex.core.engine.problems._operator_lowering import OperatorLowering, _LocalOperator, _Operator
from skcomplex.core.errors import ValidationError

pytestmark = pytest.mark.extra('physics-quantum')
QUBIT: dict[str, Any] = {
    'dimension': 2,
    'operators': {
        'x': (np.array([[0, 1], [1, 0]], dtype=complex), True),
        'y': (np.array([[0, -1j], [1j, 0]], dtype=complex), True),
        'z': (np.array([[1, 0], [0, -1]], dtype=complex), True),
        'plus': (np.array([[0, 1], [0, 0]], dtype=complex), False),
        'minus': (np.array([[0, 0], [1, 0]], dtype=complex), False),
    },
    'basis': {'up': 0, 'excited': 0, 'down': 1, 'ground': 1},
    'display': 'z',
}


class SubsystemElement(Element):
    """Subsystem whose state `psi` lies in the Hilbert space of its keywords, a qubit by default."""

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 'up',
        *,
        dimension: int | None = QUBIT['dimension'],
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] = QUBIT['operators'],
        basis: Mapping[str, int] = QUBIT['basis'],
        display: str | None = QUBIT['display'],
    ) -> None:
        super().__init__(label)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display


def _spin_space(j: float) -> dict[str, Any]:
    """Return the Hilbert space of a spin of quantum number `j`, its basis from `m = j` down to `m = -j`."""
    qutip = importlib.import_module('qutip')
    operators = {
        name: (qutip.jmat(j, component).full(), name in 'xyz')
        for name, component in (('x', 'x'), ('y', 'y'), ('z', 'z'), ('plus', '+'), ('minus', '-'))
    }
    size = int(2 * j + 1)
    return {'dimension': size, 'operators': operators, 'basis': {'up': 0, 'down': size - 1}, 'display': 'z'}


def _mode_space(quanta: int) -> dict[str, Any]:
    """Return the Hilbert space of a bosonic mode truncated at a number of quanta."""
    qutip = importlib.import_module('qutip')
    size = quanta + 1
    operators = {
        'annihilate': (qutip.destroy(size).full(), False),
        'create': (qutip.create(size).full(), False),
        'number': (qutip.num(size).full(), True),
    }
    return {'dimension': size, 'operators': operators, 'basis': {}, 'display': 'number'}


def test_operator_lowering_get_operator_of():
    """Test `OperatorLowering._get_operator_of` on a small case."""
    qutip = importlib.import_module('qutip')
    q = SR.symbol('q')
    z = _LocalOperator('z', qutip.sigmaz(), hermitian=True)
    term = var('h') * local_operator(q, SR.symbol('z'))
    assert OperatorLowering._get_operator_of(term, {q: ('q', {'z': z})}).text == 'h*q.z'


def _namespace(element, key):
    """Return the local operators of an element by name, each as an operator on the subsystem of a key."""
    operators = OperatorCompiler._get_view_of(element).get_local_operators()
    return SimpleNamespace(**{name: _Operator({((key, local),): 1}) for name, local in operators.items()})


def test_operator_exchange_term_has_three_terms():
    """Test that the XXZ exchange of two spins has the coefficients J, J, and J delta on both spins."""
    a = _namespace(SubsystemElement('a', **_spin_space(0.5)), 'a')
    b = _namespace(SubsystemElement('b', **_spin_space(0.5)), 'b')
    J, delta = symbol('J'), symbol('delta')
    operator = a.x.multiply(b.x).add(a.y.multiply(b.y)).add(a.z.multiply(b.z).multiply(delta)).multiply(J)
    assert list(operator.terms.values()) == [J, J, J * delta]
    assert operator.subsystems == [{'a', 'b'}] * 3


def test_operator_arithmetic_combines_terms():
    """Test sums, differences, scalar products, divisions, and the identity of operators."""
    q = _namespace(SubsystemElement('q'), 'q')
    assert q.z.subtract(q.z).text == '0'
    assert q.z.negate().add(1).divide(2).text == '(-1/2)*q.z + 1/2'
    assert q.x.multiply(np.float64(2.0)).text == '2.0*q.x'
    assert q.x.negate().add(2).add(q.x).text == '2'


def test_operator_product_keeps_its_order():
    """Test that a product of operators keeps the order of its factors."""
    a, m = _namespace(SubsystemElement('q'), 'q'), _namespace(SubsystemElement('m', **_mode_space(4)), 'm')
    assert a.plus.multiply(m.annihilate).text == 'q.plus*m.annihilate'
    assert m.annihilate.multiply(a.plus).text == 'm.annihilate*q.plus'


def test_operator_rejects_non_scalars():
    """Test that an operator does not combine with arrays, strings, or a divisor that is an operator."""
    q = _namespace(SubsystemElement('q'), 'q')
    with pytest.raises(ValidationError, match='cannot multiply by'):
        q.x.multiply(np.ones(2))
    with pytest.raises(ValidationError, match="cannot add 'a' of type str"):
        q.x.add('a')
    with pytest.raises(ValidationError, match='cannot subtract'):
        q.x.subtract([1, 2])
    with pytest.raises(ValidationError, match='cannot divide by'):
        q.x.divide(q.z)


def test_operator_adjoint_reverses_and_conjugates():
    """Test that the adjoint reverses products, adjoins factors, and conjugates coefficients."""
    qutip = importlib.import_module('qutip')
    a, m = _namespace(SubsystemElement('q'), 'q'), _namespace(SubsystemElement('m', **_mode_space(4)), 'm')
    adjoint = a.plus.multiply(m.annihilate).multiply(1j).get_adjoint()
    assert adjoint.text == '(-1j)*m.create*q.minus'
    assert _LocalOperator('hop', qutip.sigmap()).get_adjoint().get_adjoint().name == 'hop'


def test_spin_local_operators_match_qutip():
    """Test that spin operators are QuTiP's angular momentum matrices."""
    qutip = importlib.import_module('qutip')
    operators = OperatorCompiler._get_view_of(SubsystemElement('s', **_spin_space(1))).get_local_operators()
    for name, component in (('x', 'x'), ('y', 'y'), ('z', 'z'), ('plus', '+'), ('minus', '-')):
        assert np.allclose(operators[name].matrix.toarray(), qutip.jmat(1, component).full())


def test_qubit_local_operators_are_pauli_matrices():
    """Test that qubit operators are the Pauli matrices and their ladder operators."""
    qutip = importlib.import_module('qutip')
    operators = OperatorCompiler._get_view_of(SubsystemElement('q')).get_local_operators()
    assert np.allclose(operators['x'].matrix.toarray(), qutip.sigmax().full())
    assert np.allclose(operators['minus'].matrix.toarray(), qutip.sigmam().full())


def test_mode_local_operators_match_qutip():
    """Test that mode operators are QuTiP's truncated ladder and number operators."""
    qutip = importlib.import_module('qutip')
    operators = OperatorCompiler._get_view_of(SubsystemElement('a', **_mode_space(4))).get_local_operators()
    assert np.allclose(operators['annihilate'].matrix.toarray(), qutip.destroy(5).full())
    assert np.allclose(operators['number'].matrix.toarray(), qutip.num(5).full())


def test_initial_vector_resolves_labels_and_vectors():
    """Test that initial states come from labels, indices, and normalised vectors."""
    spin = SubsystemElement('s', psi='down', **_spin_space(0.5))
    assert OperatorCompiler._get_view_of(spin).get_initial_vector().tolist() == [0, 1]
    mode = SubsystemElement('a', psi=2, **_mode_space(2))
    assert OperatorCompiler._get_view_of(mode).get_initial_vector().tolist() == [0, 0, 1]
    vector = np.array([1, 1j]) / np.sqrt(2)
    assert np.allclose(OperatorCompiler._get_view_of(SubsystemElement('q', psi=vector)).get_initial_vector(), vector)


@pytest.mark.parametrize('initial', ['left', 7, [1.0, 1.0]])
def test_initial_vector_rejects_unknown_states(initial):
    """Test that unknown labels and unnormalised vectors raise an error."""
    with pytest.raises(ValidationError, match=r'basis state|Normalise'):
        OperatorCompiler._get_view_of(SubsystemElement('q', psi=initial)).get_initial_vector()


def test_operators_keep_the_projectors_and_the_adjacency_of_their_space():
    """Test that an element's operators keep the projectors, the adjacency, and the Laplacian of its Hilbert space."""
    adjacency = nx.to_numpy_array(nx.cycle_graph(4))
    projector = np.zeros((4, 4))
    projector[2, 2] = 1.0
    operators = {
        'adjacency': (adjacency, True),
        'laplacian': (adjacency - np.diag(adjacency.sum(axis=1)), True),
        'site_2': (projector, True),
    }
    site = SubsystemElement('p', psi=0, dimension=4, operators=operators, basis={}, display=None)
    operators = OperatorCompiler._get_view_of(site).get_local_operators()
    assert operators['site_2'].matrix.toarray()[2, 2] == 1
    assert operators['adjacency'].matrix.sum() == 8
    assert operators['laplacian'].matrix.toarray()[0, 0] == -2
