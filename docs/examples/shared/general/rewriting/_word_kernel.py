"""String rewriting system of one word, compiled to array passes."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression

from shared.general.rewriting import _word
from shared.general.rewriting._base_structure import BaseStructure
from shared.general.rewriting._errors import RewritingError
from shared.general.rewriting._production import ProductionLaw
from shared.general.rewriting._rewriting_loops import (
    ACTION_CODES,
    DRAW,
    LEFT,
    MOVE,
    PITCH_DOWN,
    PITCH_UP,
    POP,
    PUSH,
    REVERSE,
    RIGHT,
    ROLL_LEFT,
    ROLL_RIGHT,
    _neighbors,
    _walk_word,
)
from shared.general.rewriting._word_structure import WordStructure
from shared.general.rewriting.types import Letters, Module
from skcomplex.core.engine.problems import BaseKernel, ExpressionPrinter, RunState
from skcomplex.core.engine.types import Arrays

IDENTIFIER = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
PROBABILITY_TOLERANCE = 1e-9
SPACE_DIMENSION = 3
TURNS = (LEFT, RIGHT, REVERSE, PITCH_DOWN, PITCH_UP, ROLL_LEFT, ROLL_RIGHT)


@dataclass(frozen=True)
class _Parameters:
    """Parameter symbols of the rewritten elements.

    They are in the order of the parameter vector.

    Args:
        symbols:
            The symbols.

        time:
            The generation symbol.
    """

    symbols: tuple[Expression, ...]
    time: Expression


@dataclass(frozen=True)
class _Successor:
    """Successor of a production, as symbol codes and the function of its parameters."""

    codes: npt.NDArray[np.int64]
    slots: tuple[tuple[int, int], ...]
    values: Callable[..., Arrays] | None
    variables: int


@dataclass(frozen=True)
class _Group:
    """Productions of one predecessor, context, and condition.

    A matching module takes one of them.
    """

    code: int
    left: tuple[int, ...]
    right: tuple[int, ...]
    condition: Callable[..., Arrays] | None
    variables: int
    successors: tuple[int, ...] = ()
    probabilities: tuple[Callable[..., Arrays] | None, ...] = ()
    rank: tuple[int, int, int] = (0, 0, 0)


class WordKernel(BaseKernel):
    """A kernel of the string rewriting system of one word, compiled to array passes.

    It holds its alphabet, productions, and geometry.

    Unlike `PatchKernel`, which places tiles, it rewrites a string of symbols, with contexts, conditions, and
    probabilities. Choose it when the structure is a word.

    It appears in many fields. It grows the L-systems of botany, the Koch curve of mathematics, and the substitution
    sequences of computer science.

    Args:
        path:
            The path of the word.

        word:
            The word element.

        productions:
            The productions that target it.

        parameters:
            The parameter symbols of the system.

    `prepare(values)` compiles the productions, checks the probabilities of stochastic productions at the initial
    parameter values, and starts the word at its axiom, and `apply(state)` rewrites it once with the parameters and the
    random stream of the state.

    Attributes:
        values_:
            The current word with its geometry, set by `prepare` and rewritten by `apply`.

        names_:
            The symbols of the alphabet, whose positions are their codes.

        counted_:
            The symbols whose counts are states, in the order of the states.
    """

    values_: WordStructure

    def __init__(
        self,
        path: str,
        word: _word.WordElement,
        productions: Sequence[ProductionLaw],
        parameters: _Parameters,
    ) -> None:
        self.path = path
        self.word = word
        self.productions = productions
        self.parameters = parameters

    def _compile(self, values: npt.NDArray[np.float64]) -> None:
        """Compile the alphabet, the axiom, and the productions.

        They are checked, with the probabilities of stochastic productions.

        Args:
            values:
                The initial parameter values of the run.

        Raises:
            RewritingError:
                A module does not fit the alphabet, a predecessor has repeated or non-symbol parameters, or the
                probabilities of stochastic productions do not sum to one.
        """
        word, productions = self.word, self.productions
        self.max_size_ = int(word.max_size)
        arities = self._get_alphabet_of(word, productions)
        self.names_ = tuple(arities)
        self.arities_ = arities
        self.width_ = max(arities.values(), default=0)
        self.counted_ = tuple(name for name in self.names_ if IDENTIFIER.match(name))
        self.codes_, self.table_ = self._encode(self._parse_word(word.axiom, self.names_), 'the axiom')
        ignored = self._parse_word(word.ignore, self.names_) if word.ignore else []
        self.ignored_ = np.zeros(len(self.names_) + 1, dtype=np.bool_)
        self.ignored_[[self.names_.index(name) for name, _ in ignored]] = True
        self.opening_ = self.names_.index('[') if '[' in self.names_ else -2
        self.closing_ = self.names_.index(']') if ']' in self.names_ else -2
        if word.angle is not None:
            meanings = {**_word.TURTLE_SYMBOLS, **(word.symbols or {})}
            self.actions_ = np.array(
                [ACTION_CODES.get(meanings.get(name, ''), 0) for name in self.names_],
                dtype=np.int64,
            )
        self.successors_: list[_Successor] = []
        self.groups_ = self._get_groups(productions)
        self._check_probabilities(values)

    def _encode(
        self,
        modules: Sequence[Module],
        where: str,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        """Return the codes and the parameter table of numeric modules."""
        codes = np.array([self._get_code(module, where) for module in modules], dtype=np.int64)
        table = np.full((len(modules), self.width_), np.nan)
        for row, (_, parameters) in enumerate(modules):
            table[row, : len(parameters)] = [float(item) for item in parameters]
        return codes, table

    def _get_code(self, module: Module, where: str) -> int:
        """Return the code of a module after checking its number of parameters."""
        name, parameters = module
        arity = self.arities_.get(name)
        if arity is None or len(parameters) > arity:
            error_msg = (
                f'{self._get_written(module)} in {where} of word {self.path!r} does not fit the alphabet, whose '
                'symbols '
                f'and numbers of parameters are {self.arities_}.'
            )
            raise RewritingError(error_msg)
        return self.names_.index(name)

    def _get_successor(self, production: ProductionLaw, variables: list[Expression]) -> int:
        """Compile the successor of a production and return its index."""
        modules = self._parse_word(production.successor, self.names_)
        text = self._get_production_text(production)
        codes = np.array([self._get_code(module, text) for module in modules], dtype=np.int64)
        slots = [(row, column) for row, (_, parameters) in enumerate(modules) for column in range(len(parameters))]
        expressions = [modules[row][1][column] for row, column in slots]
        values = self._get_function(variables, expressions, text) if slots else None
        self.successors_.append(_Successor(codes, tuple(slots), values, len(variables)))
        return len(self.successors_) - 1

    def _get_function(
        self,
        variables: Sequence[Expression],
        expressions: Sequence[object],
        owner: str,
    ) -> Callable[..., Arrays]:
        """Return a NumPy function that evaluates expressions.

        The function takes the generation, the variables, and the parameters.

        Args:
            variables:
                The symbols bound to module parameters.

            expressions:
                The expressions.

            owner:
                The production, named in errors.

        Returns:
            function:
                The function `f(generation, *variables, *parameters)`.

        Raises:
            RewritingError:
                An expression uses a symbol that is neither a variable nor a parameter.
        """
        values = [SR(item) for item in expressions]
        symbols, time = self.parameters.symbols, self.parameters.time
        free = {item for value in values for item in value.variables()} - set(variables) - set(symbols) - {time}
        if free:
            error_msg = (
                f'{owner} uses {", ".join(sorted(map(str, free)))}, which is neither a parameter of its predecessor '
                'nor a numeric argument of its interaction. Give it as a numeric argument of the interaction that sets '
                'the production.'
            )
            raise RewritingError(error_msg)
        printer = ExpressionPrinter(time=time, compiled=True).prepare([*variables, *symbols])
        compiled = printer.apply(values).code_
        if not callable(compiled):
            error_msg = f'A compiled printer returns a function, not a {type(compiled).__name__}.'
            raise TypeError(error_msg)

        def evaluate(*arguments: object) -> Arrays:
            result = compiled(*arguments)
            if not isinstance(result, list):
                error_msg = f'{owner} evaluates to {type(result).__name__}, not a list of arrays.'
                raise RewritingError(error_msg)
            return [np.asarray(item) for item in result]

        return evaluate

    def _get_groups(self, productions: Sequence[ProductionLaw]) -> list[_Group]:
        """Return the groups of productions in the order they are tried."""
        groups: dict[tuple[str, ...] | int, _Group] = {}
        members: dict[tuple[str, ...] | int, tuple[list[int], list[Callable[..., Arrays] | None]]] = {}
        for order, production in enumerate(productions):
            text = self._get_production_text(production)
            predecessor = production.predecessor
            module = self._parse_word(predecessor)[0]
            variables = [SR(item) for item in module[1]]
            if any(not item.is_symbol() for item in variables) or len(set(variables)) < len(variables):
                error_msg = f'The predecessor of {text} must have distinct symbols as parameters.'
                raise RewritingError(error_msg)
            code = self._get_code(module, text)
            left = self._parse_word(production.left, self.names_) if production.left is not None else []
            right = self._parse_word(production.right, self.names_) if production.right is not None else []
            condition = production.condition
            key: tuple[str, ...] | int = (
                (
                    module[0],
                    ' '.join(self._get_written(item) for item in left),
                    ' '.join(self._get_written(item) for item in right),
                    str(condition),
                )
                if production.probability is not None
                else -order
            )
            if key not in groups:
                members[key] = ([], [])
                groups[key] = _Group(
                    code=code,
                    left=tuple(self._get_code(item, text) for item in left),
                    right=tuple(self._get_code(item, text) for item in right),
                    condition=(None if condition is None else self._get_function(variables, [condition], text)),
                    variables=len(variables),
                    rank=(0 if left or right else 1, 0 if condition is not None else 1, order),
                )
            successors, probabilities = members[key]
            successors.append(self._get_successor(production, variables))
            probability = production.probability
            probabilities.append(None if probability is None else self._get_function([], [probability], text))
        found = [
            replace(group, successors=tuple(members[key][0]), probabilities=tuple(members[key][1]))
            for key, group in groups.items()
        ]
        return sorted(found, key=lambda group: group.rank)

    def _get_weights(
        self,
        group: _Group,
        values: npt.NDArray[np.float64],
        generation: int,
    ) -> npt.NDArray[np.float64]:
        """Return the probabilities of the productions of a group.

        They are checked to sum to one.
        """
        weights = np.array(
            [1.0 if item is None else float(item(generation, *values)[0]) for item in group.probabilities],
        )
        if len(weights) > 1 and abs(weights.sum() - 1.0) > PROBABILITY_TOLERANCE:
            error_msg = (
                f'The stochastic productions of {self.names_[group.code]!r} in word {self.path!r} have probabilities '
                f'that sum to {weights.sum():.6g}, not 1.'
            )
            raise RewritingError(error_msg)
        return weights

    def _check_probabilities(self, values: npt.NDArray[np.float64]) -> None:
        """Raise an error when the probabilities of a stochastic group do not sum to one."""
        for group in self.groups_:
            self._get_weights(group, values, 0)

    def _prepare(self, context: object) -> None:
        """Compile and check the word, and start it at generation 0 as `values_`.

        Args:
            context:
                The initial parameter values of the run.
        """
        if not isinstance(context, np.ndarray):
            error_msg = f'Word {self.path!r} starts from the initial parameter values of a run, but got {context!r}.'
            raise RewritingError(error_msg)
        self._compile(context)
        self.values_ = self._get_initial(context)

    def _apply(self, inputs: RunState | None) -> None:
        """Rewrite the current word once, every module in parallel.

        The rewrite reads the parameters and the random stream.
        """
        if inputs is None or inputs.random_state is None:
            error_msg = f'Word {self.path!r} rewrites at a state with a random stream, but got {inputs!r}.'
            raise RewritingError(error_msg)
        self.values_ = self._rewrite(self.values_, inputs.p, inputs.random_state)

    def _get_initial(self, values: npt.NDArray[np.float64]) -> WordStructure:
        """Return the word at generation 0, the axiom with its geometry."""
        del values
        return self._get_structure(self.codes_, self.table_, 0)

    def get_counts(self, word: WordStructure) -> list[float]:
        """Return the count of every counted symbol and the size of a word.

        Args:
            word:
                The word.

        Returns:
            counts:
                The counts, in the order of the states.
        """
        totals = np.bincount(word.codes, minlength=len(self.names_))
        return [float(totals[self.names_.index(name)]) for name in self.counted_] + [float(word.parts)]

    def _get_context(
        self,
        codes: npt.NDArray[np.int64],
        links: npt.NDArray[np.int64],
        rows: npt.NDArray[np.intp],
        context: Sequence[int],
    ) -> npt.NDArray[np.bool_]:
        """Return which rows have neighbours that spell a context.

        The neighbour links are followed.
        """
        index = rows.astype(np.int64)
        matched = np.ones(len(rows), dtype=bool)
        for code in context:
            index = np.where(index >= 0, links[np.maximum(index, 0)], -1)
            matched &= (index >= 0) & (codes[np.maximum(index, 0)] == code)
        return matched

    def _choose(
        self,
        word: WordStructure,
        values: npt.NDArray[np.float64],
        rng: np.random.Generator,
    ) -> npt.NDArray[np.int64]:
        """Return the successor of every module, or -1 for modules no production rewrites."""
        codes, table, generation = word.codes, word.parameters, word.generation
        chosen = np.full(len(codes), -1, dtype=np.int64)
        links = None
        if any(group.left or group.right for group in self.groups_):
            links = _neighbors(codes, self.ignored_, self.opening_, self.closing_)
        draws = rng.random(len(codes)) if any(len(group.successors) > 1 for group in self.groups_) else None
        for group in self.groups_:
            rows = np.flatnonzero((codes == group.code) & (chosen < 0))
            if not len(rows):
                continue
            keep = np.ones(len(rows), dtype=bool)
            if group.left and links is not None:
                keep &= self._get_context(codes, links[0], rows, group.left[::-1])
            if group.right and links is not None:
                keep &= self._get_context(codes, links[1], rows, group.right)
            if group.condition is not None:
                columns = [table[rows, column] for column in range(group.variables)]
                keep &= np.broadcast_to(np.asarray(group.condition(generation, *columns, *values)[0], bool), keep.shape)
            rows = rows[keep]
            successors = np.asarray(group.successors)
            if len(successors) == 1 or draws is None:
                chosen[rows] = successors[0]
                continue
            bins = np.cumsum(self._get_weights(group, values, generation))
            picks = np.minimum(np.searchsorted(bins, draws[rows], side='right'), len(successors) - 1)
            chosen[rows] = successors[picks]
        return chosen

    def _rewrite(
        self,
        word: WordStructure,
        values: npt.NDArray[np.float64],
        rng: np.random.Generator,
    ) -> WordStructure:
        """Return the word of the next generation, every module rewritten in parallel.

        Args:
            word:
                The word.

            values:
                The parameter values.

            rng:
                The random stream of stochastic productions.

        Returns:
            word:
                The next word with its geometry.

        Raises:
            RewritingError:
                The next word would exceed the maximum size, or stochastic probabilities do not sum to one.
        """
        codes, table, generation = word.codes, word.parameters, word.generation
        chosen = self._choose(word, values, rng)
        lengths = np.array([len(item.codes) for item in self.successors_] + [1], dtype=np.int64)[chosen]
        size = int(lengths.sum())
        if size > self.max_size_:
            error_msg = (
                f'Word {self.path!r} would reach {size} symbols at generation {generation + 1}, above its maximum size '
                f'{self.max_size_}. Raise max_size or run fewer generations.'
            )
            raise RewritingError(error_msg)
        offsets = np.cumsum(lengths) - lengths
        new_codes = np.empty(size, dtype=np.int64)
        new_table = np.full((size, self.width_), np.nan)
        kept = np.flatnonzero(chosen < 0)
        new_codes[offsets[kept]] = codes[kept]
        new_table[offsets[kept]] = table[kept]
        for index, successor in enumerate(self.successors_):
            rows = np.flatnonzero(chosen == index)
            if not len(rows):
                continue
            starts = offsets[rows]
            for position, code in enumerate(successor.codes):
                new_codes[starts + position] = code
            if successor.values is None:
                continue
            columns = [table[rows, column] for column in range(successor.variables)]
            results = successor.values(generation, *columns, *values)
            for (position, column), result in zip(successor.slots, results, strict=True):
                new_table[starts + position, column] = result
        return self._get_structure(new_codes, new_table, generation + 1)

    def _get_structure(
        self,
        codes: npt.NDArray[np.int64],
        table: npt.NDArray[np.float64],
        generation: int,
    ) -> WordStructure:
        """Return a word with the segments its geometry draws."""
        frozen_codes = BaseStructure._get_frozen(codes, np.int64)
        frozen_table = BaseStructure._get_frozen(table, np.float64)
        if self.word.angle is None:
            return WordStructure(self.names_, frozen_codes, frozen_table, generation)
        segments, depths = self._interpret(self.word, self.actions_[codes], table, generation)
        strokes = BaseStructure._get_frozen(segments, np.float64)
        frozen_depths = BaseStructure._get_frozen(depths, np.int64)
        return WordStructure(
            self.names_,
            frozen_codes,
            frozen_table,
            generation,
            strokes=strokes,
            depths=frozen_depths,
        )

    @staticmethod
    def _get_alphabet_of(word: _word.WordElement, productions: Sequence[ProductionLaw]) -> dict[str, int]:
        """Return the arity of every symbol.

        It is declared, or taken from the axiom and the productions.
        """
        if isinstance(word.alphabet, Mapping):
            return {str(name): int(arity) for name, arity in word.alphabet.items()}
        declared = dict.fromkeys(word.alphabet, 0) if isinstance(word.alphabet, str) else {}
        found: dict[str, int] = {}
        parts: list[Letters] = [word.axiom, *word.ignore]
        for production in productions:
            parts += [production.predecessor, production.successor, production.left or '', production.right or '']
        for part in parts:
            for name, parameters in WordKernel._parse_word(part, list(declared)):
                found[name] = max(found.get(name, 0), len(parameters))
        if word.alphabet is None:
            return found
        unknown = sorted(set(found) - set(declared))
        if unknown:
            error_msg = (
                f'Word {word.label!r} uses the symbol {unknown[0]!r}, which is not in its alphabet {word.alphabet!r}.'
            )
            raise RewritingError(error_msg)
        return {name: found.get(name, 0) for name in declared}

    @staticmethod
    def _parse_word(value: Letters, names: Sequence[str] = ()) -> list[Module]:
        """Return the modules of a word.

        The word is a string of one-character symbols, a module, or a sequence of both. A string item of a sequence is
        one symbol when it is a declared name or one character long, and a string of one-character symbols otherwise.

        Args:
            value:
                The word.

            names:
                The declared symbol names, which may be longer than one character.

        Returns:
            modules:
                The modules of the word, each a pair of its name and its parameters.
        """
        if ProductionLaw._is_module(value):
            return [cast('Module', value)]
        if isinstance(value, str):
            return [(value, ())] if value in names else [(item, ()) for item in value]
        items = cast('Sequence[str | Module]', value)
        return [module for item in items for module in WordKernel._parse_word(item, names)]

    @staticmethod
    def _get_written(module: Module) -> str:
        """Return a module as written, such as `A(x, 2)`."""
        name, parameters = module
        if not parameters:
            return name
        return f'{name}({", ".join(str(item) for item in parameters)})'

    @staticmethod
    def _get_production_text(production: ProductionLaw) -> str:
        """Return a production as written, such as `B < A → B`, for error messages."""
        head = WordKernel._get_written(WordKernel._parse_word(production.predecessor)[0])
        if production.left is not None:
            left = WordKernel._parse_word(production.left)
            head = f'{"".join(WordKernel._get_written(module) for module in left)} < {head}'
        if production.right is not None:
            right = WordKernel._parse_word(production.right)
            head = f'{head} > {"".join(WordKernel._get_written(module) for module in right)}'
        modules = WordKernel._parse_word(production.successor)
        separator = ' ' if any(parameters for _, parameters in modules) else ''
        return f'{head} → {separator.join(WordKernel._get_written(module) for module in modules)}'

    @staticmethod
    def _interpret(
        word: _word.WordElement,
        actions: npt.NDArray[np.int64],
        table: npt.NDArray[np.float64],
        generation: int,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Return the segments and branch depths a word geometry draws for a word.

        They are drawn for the actions of the modules of the word.

        Args:
            word:
                The word element, whose angle, step, contraction, dimension, and heading draw it.

            actions:
                The action code of every module.

            table:
                The parameters of every module, whose first column overrides the step or the angle.

            generation:
                The generation, which scales the step by the contraction.

        Returns:
            segments:
                The segments of shape `(k, 2, d)`.

            depths:
                The branch depth of every segment.
        """
        step = word.step * word.contraction**generation
        angle, heading = np.deg2rad(cast('float', word.angle)), np.deg2rad(word.heading)
        values = table[:, 0].copy() if table.shape[1] else np.full(len(actions), np.nan)
        turns = np.isin(actions, TURNS)
        values[turns] = np.deg2rad(values[turns])
        if word.dimension == SPACE_DIMENSION or np.isin(actions, (PUSH, POP)).any():
            segments, depths = _walk_word(actions, values, step, angle, heading)
            return segments[..., : word.dimension], depths
        turn = np.where(np.isnan(values), angle, values)
        turn = np.select([actions == LEFT, actions == RIGHT, actions == REVERSE], [turn, -turn, np.pi], 0.0)
        headings = heading + np.cumsum(turn)
        moves = (actions == DRAW) | (actions == MOVE)
        lengths = np.where(moves, np.where(np.isnan(values), step, values), 0.0)
        steps = lengths[:, None] * np.stack([np.cos(headings), np.sin(headings)], axis=1)
        ends = np.cumsum(steps, axis=0)
        drawn = actions == DRAW
        segments = np.stack([(ends - steps)[drawn], ends[drawn]], axis=1)
        return segments, np.zeros(len(segments), dtype=np.int64)
