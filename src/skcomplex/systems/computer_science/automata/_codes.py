"""Rule codes of cellular automata: Wolfram numbers and life-like rules.

The Wolfram numbers code the elementary rules.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
from collections.abc import Iterable
from dataclasses import dataclass

ELEMENTARY_RULES = 256


@dataclass(frozen=True)
class Wolfram:
    """Elementary cellular automaton by its Wolfram number.

    The rule reads the left, centre, and right cells. A local rule takes it as its value and reads it through
    `get_table()`.

    Args:
        number:
            The rule number from 0 to 255.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import Wolfram
        >>> Wolfram(30).get_table()[(1, 0, 0)]
        1
    """

    number: int

    def get_table(self) -> dict[tuple[int, ...], int]:
        """Return the rule as a table of the eight patterns.

        Returns:
            table:
                The next value of every pattern of the left, centre, and right cells.

        Raises:
            ValueError:
                The number is outside 0 to 255.
        """
        if not 0 <= self.number < ELEMENTARY_RULES:
            error_msg = f'A Wolfram rule number is between 0 and 255, but it is {self.number}.'
            raise ValueError(error_msg)
        patterns = itertools.product((0, 1), repeat=3)
        return {pattern: (self.number >> (4 * pattern[0] + 2 * pattern[1] + pattern[2])) & 1 for pattern in patterns}


def life(born: Iterable[int] = (3,), survive: Iterable[int] = (2, 3)) -> dict[tuple[int, int], int]:
    """Return a life-like rule in the notation `B3/S23` of Conway's Game of Life.

    It is the mapping of an outer totalistic rule, such as
    `UpdateLaw(s.target.alive, life(), neighborhood=MOORE, rule='outer-totalistic')`.

    Args:
        born:
            The numbers of live neighbours that bring a dead cell to life.

        survive:
            The numbers of live neighbours that keep a live cell alive.

    Returns:
        rule:
            The next value of every pair of the value of a cell and the number of its live neighbours.

    Examples:
        >>> from skcomplex.systems.computer_science.automata import life
        >>> rule = life()
        >>> rule[(0, 3)], rule[(1, 2)], (1, 4) in rule
        (1, 1, False)
    """
    return {**{(0, count): 1 for count in born}, **{(1, count): 1 for count in survive}}
