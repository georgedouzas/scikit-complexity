"""The gas molecules that the ideal gas and Lennard-Jones fluid scripts share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from shared.general.elements import PointElement


class GasMoleculeElement(PointElement):
    """Molecule of an ideal gas, drawn as a point coloured by its velocity."""

    _visual = ('points', {'position': 'x', 'color_by': "x'", 'states': ()})
