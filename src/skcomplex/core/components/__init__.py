"""Define the components of a system.

An element holds values, such as `Element('ball', values={'x': 10.0, 'm': 1.0})`, an interaction reads them through its
roles and states its laws in `laws_` when it is prepared, a law is one equation or rule for one value, and a space
places the members of a group. The base of every component lives in `base`, and each kind of component in its own
subpackage.
"""

__all__: list[str] = []
