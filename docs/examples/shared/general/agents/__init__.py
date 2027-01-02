"""Define the agent rules that the systems of several fields share.

Agents move, give birth and die, choose among options, imitate their neighbours, and evolve their strategies.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.general.agents._birth_death import BirthDeathInteraction
from shared.general.agents._choice import ChoiceInteraction
from shared.general.agents._evolution import EvolutionInteraction
from shared.general.agents._imitation import ImitationInteraction
from shared.general.agents._movement import MovementInteraction

__all__: list[str] = [
    'BirthDeathInteraction',
    'ChoiceInteraction',
    'EvolutionInteraction',
    'ImitationInteraction',
    'MovementInteraction',
]
