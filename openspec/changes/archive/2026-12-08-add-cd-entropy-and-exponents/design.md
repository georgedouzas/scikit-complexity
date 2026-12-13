## Context

`entropy` in `src/skcomplex/core/analysis/_entropy.py` dispatches the distribution kinds of `MEASURES` through
`_compute_distribution`, which reads symbols or a probability vector with `_distribution` and keeps the nonzero
probabilities. The settings come from `KINDS` through `_get_kind_params`. `scaling` in
`src/skcomplex/core/analysis/_scaling.py` returns a `ScalingResult` whose `exponent` holds one exponent per series for
most kinds, and whose kinds read series, fields, points, or a mapping from size to samples.

The `(c, d)` classes come from Hanel and Thurner (2011) and Thurner, Hanel, and Klimek (2018), Sec. 6.3-6.4: the trace
form `S = sum g(p_i)` with `g(zx) / g(x) -> z^c` and `g(x^(1+a)) / (x^(ac) g(x)) -> (1 + a)^d` as `x -> 0`. The
tutorial on generalised entropies notes that the boxed eq. 6.57 of the book states `0 <= c < 1`, while Theorem 1 just
before proves `0 < c <= 1`, the range with the classical case `c = 1`, so the box is a misprint.

## Goals / Non-Goals

**Goals:**
- The entropy `S_{c,d}` of eq. 6.59, with Shannon and Tsallis at their points.
- An estimate of `(c, d)` from a table of `ln W(N)` that is exact for exponential, algebraic, and stretched
  exponential growth.

**Non-Goals:**
- Counting `W(N)` of a system. The caller supplies `ln W`, from a formula, an enumeration, or the number of decisions of
  a process, as for the ageing walk.
- The maximum-entropy distributions of the `(c, d)` class, which need the Lambert W function.
- `d <= -1`, where `Gamma(1 + d, x)` has no form in `scipy.special.gammaincc`.

## Decisions

- **The form of eq. 6.59.** `S_{c,d}(p) = (e r / c) sum_i Gamma(1 + d, 1 - c ln p_i) - r` with
  `r = 1 / (1 - c + c d)`, computed as `gamma(1 + d) * gammaincc(1 + d, 1 - c ln p_i)`, since `gammaincc` is the
  regularized upper incomplete gamma function. It is in nats, as the Tsallis kind is, and reads no `base`. Thurner
  writes the general form, eq. 6.49, with a free constant `r`; the choice `1 / (1 - c + c d)` is his, made for `d > 0`
  and valid at `d = 0`. The additive constants stay, so `(1, 1)` gives `1 + H` and `(q, 0)` gives `(S_q + 1) / q`,
  eqs. 6.61 and 6.62, as the book and the tutorial state them. The alternative, subtracting the constant so `(1, 1)`
  gives `H`, would leave the published formula and break the comparison with the tutorial.
- **Range check.** `_get_kind_params` gives `c` and `d`, and `entropy` raises `AnalysisError` unless `0 < c <= 1`,
  `d > -1`, and `1 - c + c d > 0`, stating the range. Defaults are `c = 1` and `d = 1`, the Shannon class.
- **The exponents by a line, not by the limits.** The limits of eqs. 6.77-6.78 cannot be read from finite sizes
  directly: putting the finite-size `c(N) = 1 - W / (N W')` into `d = ln W (W / (N W') + c - 1)` gives 0 at every size,
  whatever `W` is, because `d` needs the limit of `c`. Writing `y = W / (N W')` and `L = ln W`, the limits say that
  `y = (1 - c) + d / L + o(1 / L)`. So the kind fits the line of `y` against `1 / L` by least squares over the sizes
  of the fit, with intercept `1 - c` and slope `d`. The line is exact for `W = e^(lambda N)` (`y = 1 / L`),
  `W = N^b` (`y = 1 / b`), and `W = e^(lambda N^gamma)` (`y = 1 / (gamma L)`), and a prototype gives `(0.99997,
  0.994)` for `2^N` on 10 to 1000, `(0.6667, 0.0000)` for `N^3`, and `(1.0000, 1.9999)` for `e^(N^0.5)`. `N W' / W` is
  `np.gradient` of `L` against `ln N`.
- **Kind `'entropy-class'` of `scaling`.** It reads series of `ln W`, one row per size, with the settings `sizes`, the
  sizes `N`, required, and `fit_sizes`, the smallest and largest size of the fit or `None` for all. The ageing walk
  needs the fit from `10^5` on: over every size its `d` is 0.92, over the tail 1.995. `exponent` holds `(c, d)` per
  series, an array of shape `(series, 2)`, `scales` the sizes, and a new field `ratios` the ratio `W / (N W')` at every
  size, so the caller can plot the line. Fewer than three sizes, sizes that do not grow, or an `ln W` that does not grow
  raise `AnalysisError`. A kind of `scaling` rather than a new analysis, because the exponents are scaling exponents of
  `W(N)`, as `'allometric'` reads `y ~ N^b`.
- **Libraries surveyed.** `dit` 2.3 has `dit.other.renyi_entropy` and `tsallis_entropy` but no `(c, d)`-entropy, and no
  library on PyPI estimates the class exponents. SciPy 1.18 gives `special.gammaincc` and `special.gamma`. So both are
  short adapters over SciPy and NumPy.
- **Placement.** Step 2: a kind of the core analyses `entropy` and `scaling`, in `core/analysis`. Domains: statistical
  physics of non-ergodic systems, path-dependent processes such as Pólya urns and ageing walks, sample-space-reducing
  processes, growing networks, and linguistics.

## Risks / Trade-offs

- [Slow logarithmic corrections, such as `W = N^b (ln N)^k`, converge to `d = -k/b` only as `1 / ln N`] → The
  docstring says the fit reads the leading terms and that `fit_sizes` should keep the largest sizes; the guide shows
  `ratios` against `1 / ln W`.
- [`ln W` of a stepwise count, such as decisions, has a noisy derivative] → The scenario of the ageing walk reads the
  decision times, where `W` changes, as the sizes.
