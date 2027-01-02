"""Share the group spaces of the tests of the problems."""

import functools
from collections.abc import Callable, Hashable, Sequence
from typing import ClassVar, cast

import numpy as np
import numpy.typing as npt

from skcomplex.components.spaces import BaseNeighborhood, BaseSpace

IDENTITY = '1'
INVERSE = '^-1'

type Letter = Callable[[Hashable], Hashable]


class WordNeighborhood(BaseNeighborhood):
    """Memory set of words of a group, each word `s` read from the site `g` at the site `g s`."""

    def __init__(self, elements: Sequence[str], *, label: str = 'neighborhood') -> None:
        super().__init__(label)
        self.elements = elements

    def _get_spaces(self) -> tuple[type, ...]:
        """Return the class of the spaces the memory set is read on, the group spaces."""
        return (GroupSpace,)


class TranslatedNeighborhood(BaseNeighborhood):
    """Memory set of words `s` read from the site `g` at the site `g x(g) s`, where `x(g)` is the value of the cell."""

    def __init__(self, elements: Sequence[str] = (IDENTITY,), *, label: str = 'neighborhood') -> None:
        super().__init__(label)
        self.elements = elements

    def _is_translated(self) -> bool:
        """Check whether the sites read move with the values of the cells, which they do."""
        return True


class GroupSpace(BaseSpace):
    """Space of the elements of a group within a ball of words, numbered by word length and order of discovery.

    The letters act on an element from the right, in the order `a, a^-1, b, b^-1, ...`, and a neighbour outside the
    ball reads the value `fill`.
    """

    _space_tag: ClassVar[str] = 'lattice'

    def __init__(
        self,
        letters: Sequence[Letter],
        identity: Hashable,
        *,
        ball: int | None = None,
        fill: float = 0.0,
        label: str = 'space',
    ) -> None:
        super().__init__(label)
        self.letters = letters
        self.identity = identity
        self.ball = ball
        self.fill = fill

    def _prepare(self, context: None = None) -> None:
        """Enumerate the elements within the ball and set the site of every element times every letter."""
        super()._prepare(context)
        sites, elements = {self.identity: 0}, [self.identity]
        words: list[tuple[int, ...]] = [()]
        for element, word in zip(elements, words, strict=False):
            if self.ball is not None and len(word) >= self.ball:
                continue
            for index, letter in enumerate(self.letters):
                image = letter(element)
                if image not in sites:
                    sites[image] = len(elements)
                    elements.append(image)
                    words.append((*word, index))
        self.words_ = words
        self.generator_table_ = np.array(
            [[sites.get(letter(element), -1) for letter in self.letters] for element in elements],
            dtype=np.intp,
        )
        self.size_ = len(elements)
        self.n_dim_ = 1
        self.shape_ = (self.size_,)
        self.periodic_ = self.ball is None
        self.default_visual_ = None
        self.positions_ = np.arange(self.size_, dtype=float)[:, None]

    def _walk(self, letters: Sequence[int]) -> npt.NDArray[np.intp]:
        """Return the site of every site times a word of letters, `size_` outside the ball."""
        sites = np.arange(self.size_)
        for letter in letters:
            inside = sites >= 0
            sites = np.where(inside, self.generator_table_[np.where(inside, sites, 0), letter], -1)
        return np.where(sites >= 0, sites, self.size_)

    @staticmethod
    def _parse(word: str) -> list[int]:
        """Return the letters of a word such as `'a*b^-1'`, none for the identity."""
        tokens = [token.strip() for token in word.split('*') if token.strip() != IDENTITY]
        return [2 * (ord(token[0]) - ord('a')) + token.endswith(INVERSE) for token in tokens]

    def _has_sites(self) -> bool:
        """Check whether the space has sites joined by neighbours, its group elements."""
        return True

    def _get_default_neighborhood(self) -> WordNeighborhood:
        """Return the memory set of the generators and their inverses."""
        names = [chr(ord('a') + index) for index in range(len(self.letters) // 2)]
        return WordNeighborhood(tuple(word for name in names for word in (name, f'{name}{INVERSE}')))

    def _get_index_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the site `g s` of every site `g` and word `s` of a memory set."""
        words = neighborhood.prepare().elements
        return np.column_stack([self._walk(self._parse(word)) for word in words])

    def _get_translation_table(self, neighborhood: BaseNeighborhood) -> npt.NDArray[np.intp]:
        """Return the site of `g h s` for every site `g`, site `h`, and word `s` of a translated memory set."""
        products = np.column_stack([self._walk(word) for word in self.words_])
        layers = [np.append(self._walk(self._parse(word)), self.size_)[products] for word in neighborhood.elements]
        return np.stack(layers, axis=-1)


def _permute(element: Hashable, permutation: Sequence[int]) -> Hashable:
    """Return the image of a tuple of points under a permutation."""
    return tuple(permutation[point] for point in cast(tuple[int, ...], element))


def _permutation_group(cycles: Sequence[Sequence[tuple[int, ...]]], n_points: int) -> GroupSpace:
    """Return the space of the group of permutations of points `1, ..., n_points` generated by products of cycles."""
    letters: list[Letter] = []
    for generator in cycles:
        image = list(range(n_points))
        for cycle in generator:
            for position, point in enumerate(cycle):
                image[point - 1] = cycle[(position + 1) % len(cycle)] - 1
        inverse = [int(point) for point in np.argsort(image)]
        letters.extend(functools.partial(_permute, permutation=permutation) for permutation in (image, inverse))
    return GroupSpace(letters, tuple(range(n_points)))


def _multiply(element: Hashable, symbol: int) -> Hashable:
    """Return the reduced word of a word times a generator or its inverse."""
    word = cast(tuple[int, ...], element)
    return word[:-1] if word and word[-1] == -symbol else (*word, symbol)


def _free_group(n_generators: int, *, ball: int | None = None, fill: float = 0.0) -> GroupSpace:
    """Return the space of the free group of a number of generators, its elements reduced words."""
    letters: list[Letter] = [
        functools.partial(_multiply, symbol=symbol)
        for generator in range(1, n_generators + 1)
        for symbol in (generator, -generator)
    ]
    return GroupSpace(letters, (), ball=ball, fill=fill)
