"""Automata shared by the computer science scripts.

The package holds the Cayley graph of a finitely generated group, the memory sets that cells on it read, the
neighbourhood that moves with the value of a cell, and the visual that draws the graph. It also holds the cells, rule
codes, and rules that several automata use, and the free group.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.computer_science.automata._binary_cell import BinaryCellElement
from shared.computer_science.automata._cayley import (
    CayleySpace,
    CayleyVisual,
    MemoryNeighborhood,
    StateTranslationNeighborhood,
)
from shared.computer_science.automata._codes import Wolfram, life
from shared.computer_science.automata._generator_neighborhood import GeneratorNeighborhood
from shared.computer_science.automata._group_cell import GroupCellElement
from shared.computer_science.automata._groups import free_group
from shared.computer_science.automata._life_rule import LifeRuleInteraction
from shared.computer_science.automata._majority_rule import MajorityRuleInteraction
from shared.computer_science.automata._pair_cell import PairCellElement
from shared.computer_science.automata._pascal_cell import PascalCellElement

__all__: list[str] = [
    'BinaryCellElement',
    'CayleySpace',
    'CayleyVisual',
    'GeneratorNeighborhood',
    'GroupCellElement',
    'LifeRuleInteraction',
    'MajorityRuleInteraction',
    'MemoryNeighborhood',
    'PairCellElement',
    'PascalCellElement',
    'StateTranslationNeighborhood',
    'Wolfram',
    'free_group',
    'life',
]
