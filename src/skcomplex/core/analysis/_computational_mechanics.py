"""Reconstruct the ε-machine of a discrete series by causal-state splitting."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from .._tags import AnalysisTags, Tags, carry_tags
from ..errors import AnalysisError
from ..types import Array, IntArray, IntTuple
from ._base import _read_series, _validate_source
from .types import DataSource


@dataclass(frozen=True)
class EpsilonMachineResult:
    """A result of `epsilon_machine`, the hidden states that predict a series.

    It holds the alphabet, the pasts that lead to each hidden state, the moves between states with their chances, how
    often each state is visited, how much memory the states hold, the statistical complexity, and how much new
    randomness each symbol brings, the entropy rate. A series `0, 0, 1` repeated has three states, a memory of `log2 3`
    bits, and no randomness. It reports the hidden states of an automaton, of the spikes of a neuron, and of a text.

    Read more in the user guide, under Analyse.

    Args:
        labels:
            The label of the series.

        alphabet:
            The distinct symbols, whose positions are the codes of the histories and of the columns.

        histories:
            The histories of every causal state, as codes of their symbols, oldest first.

        transitions:
            The state reached from every state on every symbol, -1 for symbols a state never emits.

        probabilities:
            The probability of every symbol from every state.

        stationary:
            The fraction of time spent in every state, the stationary law of the chain of states that the transitions
            and the probabilities make.

        statistical_complexity:
            The entropy of the stationary distribution of the causal states in bits.

        entropy_rate:
            The mean entropy of the next symbol given the causal state in bits.

    See Also:
        epsilon_machine: Returns this result.

    Examples:
        >>> from skcomplex.core.analysis import epsilon_machine
        >>> machine = epsilon_machine([0, 0, 1] * 300, max_length=3)
        >>> len(machine.histories), round(machine.statistical_complexity, 3), round(machine.entropy_rate, 3)
        (3, 1.585, 0.0)
    """

    labels: list[str]
    alphabet: Array
    histories: tuple[tuple[IntTuple, ...], ...]
    transitions: IntArray
    probabilities: Array
    stationary: Array
    statistical_complexity: float
    entropy_rate: float


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('series')))
def epsilon_machine(
    source: DataSource,
    *,
    variables: Sequence[str] | None = None,
    max_length: int = 3,
    alpha: float = 0.001,
) -> EpsilonMachineResult:
    """Return the smallest machine of hidden states that predicts a series of symbols.

    It groups the pasts of up to `max_length` symbols into hidden states, two pasts sharing a state when a chi-square
    test finds the same chances of the next symbol after both, and splits states until every symbol leads to one next
    state, the method CSSR. A longest past synchronizes when every past one symbol older that ends with it passes the
    same test against its state. A past that does not synchronize, such as the run of zeros of the even process, is
    dropped, and a move into it follows the longer past instead. When no past synchronizes, every past is kept. The
    fraction of time in each state is the stationary law of the machine. The machine shows how much a series remembers
    and how random it is. It finds the hidden states of a cellular automaton, of the spikes of a neuron, and of a
    written text.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array that holds one series of symbols.

        variables:
            The variable of a trajectory to read, a list of one name, or `None` for the only scalar series.

        max_length:
            The longest history, kept well below the logarithm of the series length in the alphabet size. The series
            must be longer than `max_length + 1`, since the test of synchronization reads one more symbol.

        alpha:
            The significance level of the test that splits a history from a state and of the test of synchronization.

    Returns:
        result:
            The causal states with their histories, transitions, and laws, and their entropies.

    Raises:
        AnalysisError:
            A setting is out of range, the source does not hold one series, or the longest history with one more
            symbol is not shorter than the series.

    See Also:
        symbolic: Turns a series into symbols and measures their patterns.
        markov: Fits a chain of moves between observed states.

    Examples:
        >>> from skcomplex.core.analysis import epsilon_machine
        >>> machine = epsilon_machine([0, 0, 1] * 300, max_length=3)
        >>> len(machine.histories), round(machine.statistical_complexity, 3), round(machine.entropy_rate, 3)
        (3, 1.585, 0.0)
    """
    _validate_source(epsilon_machine, source)
    if max_length < 1 or not 0 < alpha < 1:
        error_msg = (
            f'epsilon_machine has max_length={max_length!r} and alpha={alpha!r}. Use a longest history '
            'of 1 or more and an alpha between 0 and 1.'
        )
        raise AnalysisError(error_msg)
    series = _read_series(source, variables)
    if series.values.shape[1] != 1:
        error_msg = (
            f'epsilon_machine reads one series of symbols, but the source has {series.values.shape[1]}. Select one '
            'with `variables`.'
        )
        raise AnalysisError(error_msg)
    alphabet, codes = np.unique(series.values[:, 0], return_inverse=True)
    if not max_length + 1 < codes.size:
        error_msg = (
            f'The longest history and one older symbol, max_length + 1 = {max_length + 1}, must be shorter than the '
            f'series of length {codes.size}. Lower max_length.'
        )
        raise AnalysisError(error_msg)
    codes = codes.astype(np.int64)
    size = alphabet.size
    counts = [_history_counts(codes, length, size) for length in range(max_length + 2)]
    states = _determinize(_synchronize(_homogenize(counts[:-1], size, alpha), counts, alpha), counts, alpha)
    index = {history: number for number, state in enumerate(states) for history in state}
    pooled = np.asarray([_pooled(state, counts) for state in states], dtype=float)
    probabilities = pooled / pooled.sum(axis=1)[:, None]
    transitions = np.asarray([_transitions(state, states, counts, index, alpha) for state in states], dtype=np.int64)
    stationary = _stationary(transitions, probabilities)
    return EpsilonMachineResult(
        series.labels,
        alphabet,
        tuple(tuple(state) for state in states),
        transitions,
        probabilities,
        stationary,
        float(stats.entropy(stationary, base=2)),
        float(stationary @ stats.entropy(probabilities, base=2, axis=1)),
    )


def _history_counts(codes: IntArray, length: int, size: int) -> dict[IntTuple, IntArray]:
    """Return the counts of the next symbol after every observed history of a length.

    Histories are read oldest symbol first.
    """
    windows = np.lib.stride_tricks.sliding_window_view(codes, length + 1)
    weights = size ** np.arange(length, -1, -1, dtype=np.int64)
    table = np.bincount(windows @ weights, minlength=size ** (length + 1)).reshape(-1, size)
    observed = np.flatnonzero(table.sum(axis=1))
    return {
        tuple(int(index // size ** (length - 1 - place) % size) for place in range(length)): table[index]
        for index in observed
    }


def _same_law_pvalue(first: IntArray, second: IntArray) -> float:
    """Return the p-value of a chi-square test that two counts share one law.

    The counts are those of the next symbols, and the p-value is 1 when they share at most one symbol.
    """
    table = np.vstack([first, second])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] <= 1:
        return 1.0
    return float(stats.chi2_contingency(table, correction=False).pvalue)


def _is_same_law(first: IntArray, second: IntArray, alpha: float) -> bool:
    """Return whether two counts of next symbols come from one law."""
    return _same_law_pvalue(first, second) > alpha


def _pooled(state: list[IntTuple], counts: list[dict[IntTuple, IntArray]]) -> IntArray:
    """Return the counts of the next symbol pooled over the histories of a state."""
    return np.sum([counts[len(history)][history] for history in state], axis=0)


def _assign(
    child: IntTuple,
    states: list[list[IntTuple]],
    parent: list[IntTuple],
    counts: list[dict[IntTuple, IntArray]],
    alpha: float,
) -> None:
    """Add a history to a state.

    The state is its parent's, the first other state with its law, or a new one.
    """
    child_counts = counts[len(child)][child]
    for state in [parent, *(state for state in states if state is not parent)]:
        if _is_same_law(
            child_counts,
            _pooled(state, counts),
            alpha,
        ):
            state.append(child)
            return
    states.append([child])


def _homogenize(counts: list[dict[IntTuple, IntArray]], size: int, alpha: float) -> list[list[IntTuple]]:
    """Return the states of histories with the same law of the next symbol.

    They are grown one past symbol at a time.
    """
    states: list[list[IntTuple]] = [[()]]
    for length in range(len(counts) - 1):
        for state in list(states):
            children = [(symbol, *history) for history in state if len(history) == length for symbol in range(size)]
            for child in [child for child in children if child in counts[length + 1]]:
                _assign(child, states, state, counts, alpha)
    longest = len(counts) - 1
    kept = [[history for history in state if len(history) == longest] for state in states]
    return [state for state in kept if state]


def _synchronizes(
    history: IntTuple,
    state: list[IntTuple],
    counts: list[dict[IntTuple, IntArray]],
    alpha: float,
) -> bool:
    """Return whether every older extension of a history shares the law of its state.

    The law is that of the next symbol, and only the extensions observed are tested.
    """
    law = _pooled(state, counts)
    longer = counts[len(history) + 1]
    extensions = [longer[(symbol, *history)] for symbol in range(law.size) if (symbol, *history) in longer]
    return all(_is_same_law(extension, law, alpha) for extension in extensions)


def _synchronize(
    states: list[list[IntTuple]],
    counts: list[dict[IntTuple, IntArray]],
    alpha: float,
) -> list[list[IntTuple]]:
    """Return the states without the histories that do not synchronize.

    Every state is kept when no history synchronizes.
    """
    kept = [[history for history in state if _synchronizes(history, state, counts, alpha)] for state in states]
    kept = [state for state in kept if state]
    return kept or states


def _closest_state(
    word: IntTuple,
    states: list[list[IntTuple]],
    counts: list[dict[IntTuple, IntArray]],
    alpha: float,
) -> int:
    """Return the state whose law best matches the next symbol after a longer word.

    It is -1 when the word is unseen or no state shares its law.
    """
    longer = counts[len(word)]
    if word not in longer:
        return -1
    pvalues = [_same_law_pvalue(longer[word], _pooled(state, counts)) for state in states]
    best = int(np.argmax(pvalues))
    return best if pvalues[best] > alpha else -1


def _successors(
    history: IntTuple,
    states: list[list[IntTuple]],
    counts: list[dict[IntTuple, IntArray]],
    index: dict[IntTuple, int],
    alpha: float,
) -> tuple[int, ...]:
    """Return the state reached from a history on every symbol.

    It is the state of the suffix with the symbol appended when the suffix is kept, else the state that matches the
    history with the symbol appended, and -1 for symbols the history never emits.
    """
    emitted = counts[len(history)][history].tolist()
    return tuple(
        (
            (
                index[(*history[1:], symbol)]
                if (*history[1:], symbol) in index
                else _closest_state((*history, symbol), states, counts, alpha)
            )
            if count
            else -1
        )
        for symbol, count in enumerate(emitted)
    )


def _determinize(
    states: list[list[IntTuple]],
    counts: list[dict[IntTuple, IntArray]],
    alpha: float,
) -> list[list[IntTuple]]:
    """Return the states split until every symbol leads from a state to a single state."""
    while True:
        index = {history: number for number, state in enumerate(states) for history in state}
        split: list[list[IntTuple]] = []
        for state in states:
            groups: dict[IntTuple, list[IntTuple]] = {}
            for history in state:
                groups.setdefault(_successors(history, states, counts, index, alpha), []).append(history)
            split.extend(groups.values())
        if len(split) == len(states):
            return split
        states = split


def _transitions(
    state: list[IntTuple],
    states: list[list[IntTuple]],
    counts: list[dict[IntTuple, IntArray]],
    index: dict[IntTuple, int],
    alpha: float,
) -> list[int]:
    """Return the state most histories of a state reach on every symbol.

    It is -1 for symbols none of them emits.
    """
    signatures = [_successors(history, states, counts, index, alpha) for history in state]
    reached = [
        Counter(signature[symbol] for signature in signatures if signature[symbol] >= 0)
        for symbol in range(len(signatures[0]))
    ]
    return [found.most_common(1)[0][0] if found else -1 for found in reached]


def _stationary(transitions: IntArray, probabilities: Array) -> Array:
    """Return the stationary law of the chain of causal states.

    It is the left eigenvector of eigenvalue 1 of the matrix that moves from every state to its successor on every
    symbol with the probability of the symbol, with the mass of unknown successors spread over the known ones.
    """
    size = transitions.shape[0]
    matrix = np.zeros((size, size))
    for state, symbol in zip(*np.nonzero(transitions >= 0), strict=True):
        matrix[state, transitions[state, symbol]] += probabilities[state, symbol]
    totals = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, totals, out=np.full_like(matrix, 1 / size), where=totals > 0)
    values, vectors = np.linalg.eig(matrix.T)
    vector = np.abs(np.real(vectors[:, np.argmin(np.abs(values - 1))]))
    return vector / vector.sum()
