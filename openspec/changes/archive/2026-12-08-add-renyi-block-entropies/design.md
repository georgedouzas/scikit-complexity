## Context

`entropy` in `src/skcomplex/core/analysis/_entropy.py` reads its settings from `kind_params`, checked against `KINDS`
by `_get_kind_params`, so a setting a kind does not list raises the error the proposal quotes. The kinds `'block'`,
`'rate'`, and `'excess'` list `dimension` and `base`, and `_compute_blocks` sends them to `_block_entropies`, which
calls `_block_entropy` for every length. `_block_entropy` turns the sliding windows, or the square patches of a
lattice, into bytes, counts them with `_probabilities`, and takes `_shannon`. `_renyi` already computes the Rényi
entropy of a probability vector for every order, with the Shannon value at 1 and `-log max p` at `inf`, and the
permutation kind already reads `measure` and `order` with `_check_choice` against `MEASURES`.

## Goals / Non-Goals

**Goals:**
- One block-entropy path that takes a measure, so the rate and the excess entropy follow from it without new code.
- The orders 0, 2, and `inf` of the issue, and every order between.

**Non-Goals:**
- Bias corrections of the plug-in estimate, such as the Grassberger correction. The rate is estimated as now, at the
  largest block length, and its undersampling bias at long words is the caller's to control with `dimension`.
- An exact Rényi rate of a fitted Markov chain from the eigenvalue of `P^alpha`. `markov` fits the chain, and the
  eigenvalue is one line on its matrix, shown in the guide instead.
- Tsallis block entropies.

## Decisions

- **Settings, not a new kind.** The block kinds gain `measure` and `order`, as the permutation kind has them, rather
  than kinds such as `'renyi-block'`. The issue asks for this form, and it keeps one concept, the entropy of words,
  under one kind. Defaults are `measure='shannon'` and `order=2.0`, the default order of `'renyi'`.
- **`_block_entropy` takes the measure.** It keeps counting words, and hands the probabilities to `_measure_of`, which
  already dispatches Shannon and Rényi in bits, with `base` applied by a change of logarithm. `_block_entropies`,
  `_entropy_rate`, and `_excess_entropy` pass the measure and order through and do not change otherwise. The empty
  word of length 0 keeps the entropy 0 for every order.
- **Tsallis rejected.** The block kinds check `measure` against `('shannon', 'renyi')`, a tuple next to `MEASURES`, and
  raise `AnalysisError` naming both. A Tsallis rate would need a non-additive definition the issue does not ask for.
- **Order range.** A negative order raises `AnalysisError`, since `sum p^alpha` then weights unseen words by sampling
  noise. Order 0 counts distinct words, the topological entropy, and `inf` reads the most frequent word.
- **Libraries surveyed.** `dit` 2.3 has `dit.other.renyi_entropy` of a distribution but no words of a sequence, and
  the codebase already has `_renyi`, which the change reuses. `antropy` 0.2.3 and `ordpy` 1.2.3 have no block entropies.
  So the change stays an adapter over the existing counting and `_renyi`.
- **Placement.** Step 2 of the placement rule: a setting of a core analysis, in `core/analysis/_entropy.py`. Domains:
  symbolic dynamics of chaotic maps, Markov chains, texts and DNA, and configurations of lattices.

## Risks / Trade-offs

- [The min-entropy rate is noisy, since it reads one word frequency] → The guide and the docstring say so, and the
  scenario allows 0.05 bits for order `inf`.
- [Order 0 counts every word seen once, so its rate falls when long words go unseen, as the Markov chain at `m = 8`
  shows in the prototype, 0.968 instead of 1] → The docstring states that the order-0 rate needs every allowed word
  of the largest length to appear, and the guide uses `m = 6` with 200,000 symbols.
