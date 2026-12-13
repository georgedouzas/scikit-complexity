"""Configure pytest for every test path: the tests, the doctests of the package, and the docs."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import importlib


def pytest_configure() -> None:
    """Import the package's warnings in the main thread.

    The controller of a parallel run rebuilds the warnings its workers send, and Sage imports only in a main thread.
    """
    importlib.import_module('skcomplex.core.components.base')
