## 1. Master stability function

- [x] 1.1 Add the kind `'master-stability'` to `KINDS` in `src/skcomplex/core/analysis/_lyapunov.py` with `coupling`,
  `alphas`, `until`, `dt`, `transient`, and `parameters`, and raise `AnalysisError` naming a missing `coupling` or
  `alphas`, and verify the missing-settings scenario with a test in `tests/core/analysis/test_lyapunov.py`
- [x] 1.2 Add a private `_get_coupling` that turns a matrix, dotted names, or a function into `J_h` over the state
  components, and raises `AnalysisError` naming the size and the components for a matrix of another size, and verify
  the names-and-matrix-agree and matrix-of-the-wrong-size scenarios with tests
- [x] 1.3 Compile the symbolic tangent `J_g − α J_h` with `α` appended to the parameters, run one tangent vector per
  `α` through `_flow_spectrum` or `_map_spectrum`, and verify the identity-coupling scenario on the Lorenz-63 system
  and the many-values scenario, counting compilations, with tests
- [x] 1.4 Add the numeric tangent `tangent(t, x, p, q) − α J_h(x) q` for problems without written out equations and
  for coupling functions, and verify the coupled-maps scenario with the function coupling of the logistic map
- [x] 1.5 Add the field `alphas` to `LyapunovResult`, with its docstring, and verify the Rössler scenario with a test
  marked `slow`
- [x] 1.6 Document the kind in the docstring of `lyapunov`, with a doctest on the Lorenz-63 system and the identity
  coupling, and verify the doctest runs

## 2. Kuramoto frequencies

- [x] 2.1 Add `frequencies` and `frequencies_params` to `KuramotoSystem` in
  `src/skcomplex/systems/physics/synchronization/_kuramoto.py`, check both in `_check`, and draw normal, Lorentzian,
  or uniform frequencies or take the `values` of `'given'`, and verify the normal, uniform, given-frequencies, and
  unknown-option scenarios with tests in `tests/systems/physics/synchronization/test_kuramoto.py`
- [x] 2.2 Verify the Lorentzian-transition scenario with a test marked `slow`, with the frequencies given as evenly
  spaced quantiles if the random draws make it too slow
- [x] 2.3 Add tests that `KuramotoSystem(n_oscillators=5, tau=0.0)` builds one element of 5 members and the
  mean-field coupling, and that `tau=-1.0` raises `ValidationError` naming `tau`, pinning the merge of commit
  `7d73abf2a`
- [x] 2.4 Update the docstring of `KuramotoSystem` with `frequencies` and `frequencies_params`, the critical coupling
  of each distribution, and the quantile array as the `values` of `'given'`, and verify its doctests run

## 3. Documentation

- [x] 3.1 Add a master stability subsection to Chaos and long-term behaviour in `docs/overview/user_guide/analyse.md`,
  with the Laplacian eigenvalues of a network as `alphas`, and verify the page's Python blocks run under
  `pytest-markdown-docs`
- [x] 3.2 Add a section to the gallery example `docs/examples/mathematics/dynamical_systems/plot_rossler.py`, since
  the gallery keeps one example per system, which plots the master stability function of the Rössler flow coupled through `x` against `α`, as Fig. 10.4 of Datseris and
  Parlitz, and verify the gallery check passes
- [x] 3.3 Commit the kind and the option as conventional `feat` commits that reference #112, and verify
  `nox -s changelog` lists them

## 4. Verification

- [x] 4.1 Run `nox -s checks`, the tests of `tests/core/analysis/test_lyapunov.py` and
  `tests/systems/physics/synchronization`, the gallery check, and the strict docs build, and fix every finding
