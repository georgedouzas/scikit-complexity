"""Quantum realizations shared by the physics scripts.

The module holds the elements of subsystems in their Hilbert spaces, qubits and bosonic modes, and it measures operator
systems: their spectra, ground states, purity, and entanglement. The generator and dissipator laws, the operator
compiler, and the operator solvers are the library's, in `skcomplex.core.components.laws`,
`skcomplex.core.engine.compile`, and `skcomplex.core.engine.solvers`.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import inspect
import math
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated, Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from sage.all__sagemath_symbolics import CC

from skcomplex.core import systems
from skcomplex.core.analysis.types import DataSource
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.compile import OperatorCompiler
from skcomplex.core.engine.problems import BaseProblem, OperatorProblem, RunState
from skcomplex.core.engine.runtime import TrajectoryResult
from skcomplex.core.errors import AnalysisError, ParameterError, ValidationError
from skcomplex.core.extras import load_extra
from skcomplex.core.types import Array

KINDS = ('spectrum', 'ground-state', 'purity', 'entanglement')
SETTINGS = {
    'spectrum': {'n_states', 'parameters', 'sector'},
    'ground-state': {'parameters'},
    'purity': set(),
    'entanglement': {'subsystems'},
}
DIAGONAL_TOLERANCE = 1e-12
SECTOR_TOLERANCE = 1e-9
DENSE_LIMIT = 1024
_extras = ('physics-quantum',)


@dataclass(frozen=True)
class OperatorMeasuresResult:
    """A result of `operator_measures`, a spectrum, state, or entanglement.

    The purity or the entanglement is that of the states of its trajectory.

    Args:
        problem:
            The compiled operator problem.

        trajectory:
            The trajectory of `'purity'` and `'entanglement'`, or `None` for the other kinds.

        energies:
            The eigenvalues of the spectrum in increasing order, set for `'spectrum'`.

        states:
            The eigenstates of the spectrum as columns over the whole space, set for `'spectrum'`.

        energy:
            The ground state energy, set for `'ground-state'`.

        state:
            The ground state vector, set for `'ground-state'`.

        purity:
            The purity at every frame, set for `'purity'`.

        entropy:
            The entanglement entropy at every frame, set for `'entanglement'`.
    """

    problem: OperatorProblem
    trajectory: TrajectoryResult | None = None
    energies: Array | None = None
    states: npt.NDArray[np.complex128] | None = None
    energy: float | None = None
    state: npt.NDArray[np.complex128] | None = None
    purity: Array | None = None
    entropy: Array | None = None


def operator_measures(
    source: DataSource,
    *,
    kind: str = 'spectrum',
    n_states: int = 6,
    parameters: Mapping[str, object] | None = None,
    sector: tuple[Callable[[SimpleNamespace], object], float] | None = None,
    subsystems: Sequence[str] | None = None,
) -> OperatorMeasuresResult:
    """Return a spectrum, ground state, purity, or entanglement of an operator system.

    The purity and the entanglement are those of its trajectory.

    The kinds read a system or a trajectory:

    - `'spectrum'`: the lowest eigenvalues and eigenstates of the generator, by exact diagonalisation. QuTiP, of the
      extra `physics-quantum`, diagonalises small spaces densely and larger ones with a sparse eigensolver. A sector
      restricts the basis to the states with a given eigenvalue of a conserved operator that is diagonal in the product
      basis, such as the total magnetisation.
    - `'ground-state'`: the lowest eigenvalue and eigenstate of the generator.
    - `'purity'`: the purity `Tr(rho^2)` of the state of a trajectory at every frame, 1 for pure states.
    - `'entanglement'`: the von Neumann entropy of the reduced state of some subsystems at every frame of a
      trajectory, in nats.

    It appears in physics and chemistry. It finds the energy levels of a molecule, the ground state of a chain of spins,
    and the entanglement of two qubits.

    Args:
        source:
            The operator system or its compiled problem for `'spectrum'` and `'ground-state'`, or a trajectory of it.

        kind:
            The quantity to compute, one of the kinds above.

        n_states:
            The number of eigenvalues of the spectrum.

        parameters:
            Parameter values by dotted name that replace the initial ones.

        sector:
            The pair `(operator, value)` of a conserved diagonal operator, a function of the system namespace that
            returns it, and of its eigenvalue, whose basis states the spectrum keeps, or `None` for every basis state.

        subsystems:
            The keys of the subsystems to keep, such as `chain[0]`, or the path of a whole element or group.

    Returns:
        result:
            The spectrum, the ground state, the purity, or the entanglement entropy.

    Raises:
        MissingExtraError:
            The kind is `'spectrum'`, `'ground-state'`, or `'entanglement'` and the extra `physics-quantum` is not
            installed.

        AnalysisError:
            The system or the trajectory holds no operators, the sector is no pair of a function and a number, the
            sector operator is not diagonal or lacks the eigenvalue, or a subsystem is not part of the trajectory.

        ParameterError:
            A parameter name is not part of the system.
    """
    _check_choice('kind', kind, KINDS)
    _check_settings(
        'kind',
        SETTINGS[kind],
        kind=kind,
        n_states=n_states,
        parameters=parameters,
        sector=sector,
        subsystems=subsystems,
    )
    if kind == 'entanglement' and not subsystems:
        error_msg = 'operator_measures of kind entanglement needs the subsystems to keep. Give subsystems.'
        raise AnalysisError(error_msg)
    if n_states < 1:
        error_msg = f'operator_measures has n_states={n_states!r}. Use 1 or more.'
        raise AnalysisError(error_msg)
    if sector is not None and not _is_sector(sector):
        error_msg = (
            f'operator_measures has sector={sector!r}. Give a pair (operator, value) of a function of the namespace '
            'and an eigenvalue.'
        )
        raise AnalysisError(error_msg)
    if kind in {'purity', 'entanglement'}:
        if not isinstance(source, TrajectoryResult):
            error_msg = f'operator_measures of kind {kind!r} reads a trajectory, not {type(source).__name__}.'
            raise AnalysisError(error_msg)
        problem, states = _states_of(source)
        if kind == 'entanglement':
            return OperatorMeasuresResult(
                problem,
                trajectory=source,
                entropy=_entanglement(problem, states, subsystems or ()),
            )
        purity = np.sum(np.abs(states) ** 2, axis=1) ** 2 if problem.pure else np.sum(np.abs(states) ** 2, axis=(1, 2))
        return OperatorMeasuresResult(problem, trajectory=source, purity=purity)
    problem = _operator_problem(_read_system(source))
    p = _parameters_of(problem, parameters)
    if kind == 'ground-state':
        energies, states = _lowest_states(problem, p, 1, None)
        return OperatorMeasuresResult(problem, energy=float(energies[0]), state=states[:, 0])
    basis = None if sector is None else _sector_basis(problem, sector, p)
    energies, states = _lowest_states(problem, p, n_states, basis)
    return OperatorMeasuresResult(problem, energies=energies, states=states)


def _is_sector(sector: object) -> bool:
    """Return whether a sector is a pair of a function and a number."""
    pair = ('operator', 'value')
    return (
        isinstance(sector, tuple)
        and len(sector) == len(pair)
        and callable(sector[0])
        and isinstance(sector[1], int | float | np.number)
    )


def _check_choice(name: str, value: object, choices: tuple[object, ...]) -> None:
    """Raise an error for a setting that is not one of its choices."""
    if value not in choices:
        error_msg = f'operator_measures has {name}={value!r}. Use one of {", ".join(map(str, choices))}.'
        raise AnalysisError(error_msg)


def _check_settings(name: str, read: Set[str], **settings: object) -> None:
    """Raise an error for a changed setting that the choice of `name` ignores.

    A changed setting differs from its default, and the choice of `name` does not read it.
    """
    defaults = inspect.signature(operator_measures).parameters
    ignored = [
        key
        for key, value in settings.items()
        if key != name and key not in read and _is_changed(value, defaults[key].default)
    ]
    if ignored:
        error_msg = (
            f'operator_measures of {name} {settings[name]!r} does not read {", ".join(ignored)}. It reads '
            f'{", ".join(sorted(read)) or "no other setting"}.'
        )
        raise AnalysisError(error_msg)


def _is_changed(value: object, default: object) -> bool:
    """Return whether a setting differs from its default.

    Arrays and sequences are compared by their items.
    """
    if value is None or default is None:
        return value is not default
    try:
        return not np.array_equal(np.asarray(value, dtype=object), np.asarray(default, dtype=object))
    except (TypeError, ValueError):
        return value is not default


def _read_system(source: object) -> systems.BaseSystem | BaseProblem:
    """Return the problem of a trajectory, or a system or a problem as it is."""
    if isinstance(source, TrajectoryResult):
        return source.problem
    if isinstance(source, systems.BaseSystem | BaseProblem):
        return source
    error_msg = (
        f'The analysis reads a system, a problem, or a trajectory, not {type(source).__name__}. Pass one of them.'
    )
    raise AnalysisError(error_msg)


def _operator_problem(system: systems.BaseSystem | BaseProblem) -> OperatorProblem:
    """Return the operator problem of a system, compiling the composite of its components when needed."""
    problem = system if isinstance(system, BaseProblem) else OperatorCompiler().prepare(system).apply().problem_
    if not isinstance(problem, OperatorProblem):
        error_msg = f'The system compiles to the {problem.form} form, but the analysis needs operator elements.'
        raise AnalysisError(error_msg)
    return problem


def _parameters_of(problem: OperatorProblem, values: Mapping[str, object] | None) -> Array:
    """Return the initial parameter vector with some values replaced by dotted name."""
    p = problem.initial_parameters.copy()
    for name, value in (values or {}).items():
        try:
            entry, indices = problem.parameters.locate(name)
        except KeyError as error:
            error_msg = f'No parameter named {name!r}. Available names are: {", ".join(problem.parameters.names)}.'
            raise ParameterError(error_msg) from error
        p[indices] = entry.encode(value)
    return p


def _sector_basis(
    problem: OperatorProblem,
    sector: tuple[Callable[[SimpleNamespace], object], float],
    p: Array,
) -> npt.NDArray[np.intp]:
    """Return the basis states with a value as eigenvalue of a conserved operator.

    The operator is diagonal.
    """
    if problem.lowering is None:
        error_msg = 'The operator problem has no lowering of operators, so its sectors cannot be read.'
        raise AnalysisError(error_msg)
    operator, value = sector
    terms = problem.lowering.apply((operator(problem.namespaces['']), 'the sector')).kernels_
    if not terms:
        error_msg = 'The operator of a sector lowers to no term.'
        raise AnalysisError(error_msg)
    state = RunState(0.0, np.zeros(0), p)
    matrix = terms[0].matrix * terms[0].apply(state).values_
    for term in terms[1:]:
        matrix = matrix + term.matrix * term.apply(state).values_
    diagonal = matrix.diagonal()
    if abs(matrix).sum() - np.abs(diagonal).sum() > DIAGONAL_TOLERANCE:
        error_msg = 'The operator of a sector must be diagonal in the product basis, such as a sum of `z` operators.'
        raise AnalysisError(error_msg)
    basis = np.flatnonzero(np.abs(diagonal - value) < SECTOR_TOLERANCE)
    if not basis.size:
        error_msg = f'No basis state has the eigenvalue {value} of the sector operator.'
        raise AnalysisError(error_msg)
    return basis


def _states_of(trajectory: TrajectoryResult) -> tuple[OperatorProblem, npt.NDArray[np.complex128]]:
    """Return the operator problem of a trajectory and its states, one per frame."""
    problem = trajectory.problem
    if not isinstance(problem, OperatorProblem):
        error_msg = 'The trajectory is not the trajectory of an operator system.'
        raise AnalysisError(error_msg)
    return problem, np.asarray(trajectory.get_values(problem.states.names[0]))


def _lowest_states(
    problem: OperatorProblem,
    p: Array,
    k: int,
    basis: npt.NDArray[np.intp] | None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.complex128]]:
    """Return the lowest eigenvalues and eigenstates of the generator at time 0.

    They are found through QuTiP, within a basis.
    """
    dimension = math.prod(problem.dimensions)
    matrix = problem.get_generator_at(0.0, p)
    indices = np.arange(dimension) if basis is None else np.asarray(basis, dtype=np.intp)
    matrix = sp.csr_array(matrix[indices][:, indices])
    count = min(k, indices.size)
    sparse = indices.size > DENSE_LIMIT and count < indices.size - 1
    qutip = load_extra('qutip', 'physics-quantum', 'operator_measures')
    energies, kets = qutip.Qobj(matrix).eigenstates(sparse=sparse, eigvals=count)
    states = np.zeros((dimension, count), dtype=complex)
    for column, ket in enumerate(kets):
        states[indices, column] = ket.full().ravel()
    return np.real(np.asarray(energies)), states


def _entanglement(
    problem: OperatorProblem,
    states: npt.NDArray[np.complex128],
    subsystems: Sequence[str],
) -> Array:
    """Return the von Neumann entropy of the reduced state of some subsystems.

    It is given at every frame, in nats.
    """
    keep = []
    for name in subsystems:
        found = [index for index, key in enumerate(problem.subsystems) if key == name or key.startswith(f'{name}[')]
        if not found:
            error_msg = (
                f'{name} is not a subsystem of the trajectory. The subsystems are {", ".join(problem.subsystems)}.'
            )
            raise AnalysisError(error_msg)
        keep += found
    dimensions = list(problem.dimensions)
    qutip = load_extra('qutip', 'physics-quantum', 'operator_measures')
    values = []
    for state in states:
        if problem.pure:
            density = qutip.Qobj(state.reshape(-1, 1), dims=[dimensions, [1] * len(dimensions)])
        else:
            density = qutip.Qobj(state, dims=[dimensions, dimensions])
        values.append(qutip.entropy_vn(density.ptrace(sorted(set(keep)))))
    return np.asarray(values, dtype=float)


SPACE_KEYWORDS = ('dimension', 'operators', 'basis', 'display')


class SubsystemElement(Element):
    """Element whose state lies in a Hilbert space of its own, such as a qubit, a spin, or a mode.

    A subclass takes the space as the plain keywords `dimension`, the dimension of the space, `operators`, a mapping
    from operator name to its matrix and whether it is Hermitian, such as `{'z': (matrix, True)}`, `basis`, a mapping
    from the label of a basis state to its index, such as `{'up': 0, 'down': 1}`, and `display`, the operator whose
    expectation visuals show for a group, or `None` for the probabilities of the basis states. It declares one complex
    state, annotated with `CC` or `CC^dimension`. Its laws read every local operator by name, a group of such elements
    is the tensor product of their spaces in member order, and the element names `OperatorCompiler`, so a system of
    them compiles to a quantum problem by itself. A dimension of `None` takes no space.
    """

    def _get_compiler(self) -> OperatorCompiler:
        """Return the compiler of the systems of subsystems."""
        return OperatorCompiler()

    def _get_hints(self) -> dict[str, object]:
        """Return the type hint of every value argument by name, leaving out the keywords of the space."""
        return {name: hint for name, hint in super()._get_hints().items() if name not in SPACE_KEYWORDS}


def mode_space(quanta: int = 4) -> dict[str, Any]:
    """Return the Hilbert space of a bosonic mode truncated at a number of quanta.

    Its operators are `annihilate`, `create`, and `number`, built with QuTiP of the extra `physics-quantum`, and its
    basis state
    `n` holds `n` quanta. The space is the dict of the keywords `dimension`, `operators`, `basis`, and `display` of a
    mode, to unpack into it, as in `ModeElement('cavity', **mode_space(4))`.

    Args:
        quanta:
            The largest number of quanta, so the dimension is `quanta + 1`.

    Returns:
        space:
            The keywords of the Hilbert space by name.

    Raises:
        MissingExtraError:
            The extra `physics-quantum` is not installed.

        ValidationError:
            The number of quanta is not a positive integer.
    """
    if isinstance(quanta, bool) or not isinstance(quanta, int | np.integer) or quanta < 1:
        error_msg = f'A mode has quanta = {quanta!r}, which is not a positive integer.'
        raise ValidationError(error_msg)
    size = int(quanta) + 1
    qutip = load_extra('qutip', 'physics-quantum', 'mode_space')
    operators = {
        'annihilate': (qutip.destroy(size).full(), False),
        'create': (qutip.create(size).full(), False),
        'number': (qutip.num(size).full(), True),
    }
    return {'dimension': size, 'operators': operators, 'basis': {}, 'display': 'number'}


class ModeElement(SubsystemElement):
    """Bosonic mode of the Hilbert space it takes.

    The mode has `annihilate`, `create`, and `number`. The keywords of a mode truncated at a number of quanta are those
    of `mode_space(quanta)`, unpacked into it.

    Args:
        label:
            The label of the mode.

        psi:
            The state in the Hilbert space: the number of quanta, or a vector.

        dimension:
            The dimension of the Hilbert space, or `None` for no space.

        operators:
            The matrix of every local operator by name and whether it is Hermitian, such as `{'z': (matrix, True)}`.

        basis:
            The index of every basis state by label, such as `{'up': 0, 'down': 1}`.

        display:
            The operator whose expectation visuals show for a group, or `None` for the probabilities of the basis
            states, `'number'` by default.
    """

    _visual = ('expectations', {})

    def __init__(
        self,
        label: str,
        psi: Annotated[object, CC] = 0,
        *,
        dimension: int | None = None,
        operators: Mapping[str, tuple[npt.ArrayLike, bool]] | None = None,
        basis: Mapping[str, int] | None = None,
        display: str | None = 'number',
    ) -> None:
        super().__init__(label)
        self.psi = psi
        self.dimension = dimension
        self.operators = operators
        self.basis = basis
        self.display = display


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


class QubitElement(SubsystemElement):
    """Two-level system.

    The system has the Pauli matrices `x`, `y`, `z` and the ladder operators `plus` and `minus`.

    The state `'up'`, also `'excited'`, is index 0 with `z = 1`, and `'down'`, also `'ground'`, is index 1.

    Args:
        label:
            The label of the qubit.

        psi:
            The state in the Hilbert space: `'up'`, `'down'`, `'excited'`, `'ground'`, a basis index, or a vector.

        dimension:
            The dimension of the Hilbert space, 2 by default.

        operators:
            The matrix of every local operator by name and whether it is Hermitian, such as `{'z': (matrix, True)}`,
            the Pauli and ladder operators by default.

        basis:
            The index of every basis state by label, such as `{'up': 0, 'down': 1}`, those of a qubit by default.

        display:
            The operator whose expectation visuals show for a group, or `None` for the probabilities of the basis
            states, `'z'` by default.
    """

    _visual = ('expectations', {})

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


__all__: list[str] = [
    'QUBIT',
    'ModeElement',
    'OperatorMeasuresResult',
    'QubitElement',
    'SubsystemElement',
    'mode_space',
    'operator_measures',
]
