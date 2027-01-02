"""Code that several gallery scripts share: components, observers, and the checks every script runs.

The gallery runner, the documentation build, and the nox sessions put `docs/examples` on the import path, so a script
imports it as `shared`, such as `from shared.checks import check_system`. The distribution never contains it.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT
