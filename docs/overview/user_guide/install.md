# Install

This page says how to install the library, and which optional extra each feature needs.

## The core install

The core install runs every core component, the NumPy, Numba, and SciPy backends and solvers, Mesa agents, and
Rerun visualization.

```bash
pip install scikit-complexity
```

`scikit-complexity` supports Python 3.12, 3.13, and 3.14 on Linux and on macOS 13 or later with Apple silicon. Windows
has no wheels of [passagemath](https://github.com/passagemath/passagemath), so on Windows the package runs in WSL. On
Python 3.14 the install builds `memory-allocator` from source, so it needs a C compiler.

## Optional extras

An extra adds the libraries of one group of features. Install one extra, several, or `all` of them.

```bash
pip install 'scikit-complexity[physics-quantum]'
pip install 'scikit-complexity[analysis,inference]'
pip install 'scikit-complexity[all]'
```

A feature whose extra is missing stays importable. Preparing or running it raises `MissingExtraError`, which names the
feature, the extra, and the install command, as [Troubleshooting](troubleshooting.md#missingextraerror) shows.
`has_extra` says whether an extra is installed.

```python
from skcomplex.extras import has_extra

has_extra('physics-quantum')
```

| Extra | Libraries | Features |
| --- | --- | --- |
| `physics-particles` | LAMMPS, MPICH | The solver `LammpsSolver`. |
| `physics-quantum` | QuTiP | The solvers of operator dynamics. |
| `finite-elements` | scikit-fem | Cell complexes on unstructured meshes. |
| `algebra` | passagemath GAP, groups, and polyhedra, PySAT | The analyses `automaton` and `elementary_modes`. |
| `analysis` | antropy, ordpy, nolds, powerlaw, ennemi, mrestimator, pydtmc, dit, kEDM, igraph | The analyses `complexity`, `embedding`, `emergence`, `entropy`, `events`, `fit_law`, `information`, `lyapunov`, `markov`, `motifs`, `network_measures`, `partial_information`, `passage`, `renormalization`, and `scaling`. |
| `learning` | JAX, Optax, Diffrax, PySINDy, PyDMD, ReservoirPy | The backend `JaxBackend`, the solver `GradientDescentSolver`, systems with learned laws, and the experiment `identify`. |
| `inference` | SALib, Optuna, pyABC, NumPyro, pyPESTO, and the extra `learning` | The experiments `sensitivity`, `identifiability`, and `posterior_coverage`, and `calibrate` with every method but `'local'`. |
| `exchange` | PySD | The translator `SystemDynamicsTranslator` of Vensim and XMILE files. |
| `all` | Every library above | Every feature. |

Some libraries have install notes:

- kEDM, of the extra `analysis`, has no wheel for Linux on aarch64, such as a container on Apple silicon. There the
  extra leaves it out, and the kinds `'prediction'` and `'cross-mapping'` of `embedding` raise an error.

## Libraries of the gallery

Some scripts of the gallery use a library of one field, such as COBRApy for metabolic networks, ViennaRNA for the
folding of RNA, or EinsteinPy for curved spacetime. The package needs none of them and has no extra for them. The
development install below adds them through the dependency group `gallery`, and a script copied into your own project
needs the libraries it imports.

## Development

For development, clone the repository and install the project with [PDM](https://github.com/pdm-project/pdm), which
installs through [uv](https://github.com/astral-sh/uv), so both must be installed. `pdm install` installs the core
and the development tools, and `-G all` adds every extra.

```bash
git clone https://github.com/georgedouzas/scikit-complexity.git
cd scikit-complexity
pdm install -G all
```
