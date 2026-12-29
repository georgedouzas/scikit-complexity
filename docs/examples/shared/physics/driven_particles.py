"""The reservoirs and zero-range hops that the driven particle scripts share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from types import SimpleNamespace
from typing import Annotated

from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.systems import Interaction
from skcomplex.types import Role


class ReservoirInteraction(Interaction):
    """Reservoir that adds and removes particles at its sites.

    The reservoir adds one particle to each of its sites at rate `inflow` and removes one at rate `outflow`.

    A particle leaves only an occupied site. With exclusion a particle enters only an empty site. It is a transfer of
    one particle from the environment into every site, with jumps back to the environment at the outflow rate.

    Args:
        label:
            The label of the reservoir.

        sites:
            The sites in contact with the reservoir.

        inflow:
            The rate at which a particle enters a site.

        outflow:
            The rate at which a particle leaves an occupied site.

        exclusion:
            Whether a site holds at most one particle.
    """

    def __init__(
        self,
        label: str,
        *,
        sites: tuple[Role, ...],
        inflow: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        outflow: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        exclusion: bool = False,
    ) -> None:
        super().__init__(label)
        self.sites = sites
        self.inflow = inflow
        self.outflow = outflow
        self.exclusion = exclusion

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the entries and the exits of a particle at every site.

        Under exclusion a particle enters only an empty site, and a particle leaves only an occupied one.

        Args:
            context:
                The namespace of the sites, the time `t`, and the constants.
        """
        super()._prepare(context)
        self.laws_ = []
        for site in context.get_value('sites'):
            entry = context.get_value('inflow') * (1 - site.n if self.exclusion else 1)
            self.laws_ += [
                DynamicLaw(jumps={'jump': {'frequency': entry, 'change': {site.n: 1}}}),
                DynamicLaw(
                    jumps={
                        'jump': {
                            'frequency': context.get_value('outflow') * where(site.n > 0, 1, 0),
                            'change': {site.n: -1},
                        },
                    },
                ),
            ]


class ZeroRangeHopInteraction(Interaction):
    """Hop of one particle along a link.

    The particle hops forward at rate `p u(n)` and backward at rate `q u(n')`.

    The rate depends only on the occupation of the departure site, through `u(n) = 1 + b / n`. It is a transfer of one
    particle from the first site to the second, with jumps back at the reverse rate.

    Args:
        label:
            The label of the link.

        link:
            The departure and the arrival site of a forward hop.

        p:
            The forward rate scale.

        q:
            The backward rate scale.

        b:
            The strength of the decrease of `u(n)` with the occupation, 0 for a constant rate.
    """

    def __init__(
        self,
        label: str,
        *,
        link: tuple[Role, ...],
        p: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        q: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 4.0,
    ) -> None:
        super().__init__(label)
        self.link = link
        self.p = p
        self.q = q
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops forward from the first site of the link and back from the second.

        Args:
            context:
                The view of the interaction, which reads the two sites, the time, and the constants by path.
        """
        super()._prepare(context)
        first, second = (context.get_value(f'{label}.n') for label in self.link)
        p, q, b = context.get_value('p'), context.get_value('q'), context.get_value('b')
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': p * self._get_departure_rate(first, b),
                        'change': {first: -1, second: 1},
                    },
                },
            ),
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': q * self._get_departure_rate(second, b),
                        'change': {second: -1, first: 1},
                    },
                },
            ),
        ]

    @staticmethod
    def _get_departure_rate(n: Expression, b: Expression) -> Expression:
        """Return the zero-range rate `u(n) = 1 + b / n` of a site with `n` particles.

        The rate is 0 for an empty site.
        """
        return where(n > 0, 1 + b / where(n > 0, n, 1), 0)
