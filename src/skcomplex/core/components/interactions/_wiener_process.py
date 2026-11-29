"""Define the record of a set of Wiener processes that a noise role binds."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass


@dataclass(frozen=True)
class _WienerProcess:
    """A set of Wiener processes that a noise role binds.

    It is built from the tuple `(label, dimension, covariance)` of the role.
    The steps of the `dimension` processes have the covariance `h C` over a time step `h`, with `C` the covariance, or
    the identity when it is `None`. Interactions that bind processes of one label share them.
    """

    label: str
    dimension: int = 1
    covariance: object = None
