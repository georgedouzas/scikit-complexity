## Context

`epsilon_machine` in `src/skcomplex/core/analysis/_computational_mechanics.py` counts the next symbol after every
history up to `max_length` with `_history_counts`. `_homogenize` grows the states one past symbol at a time, adding a
history to its parent's state, to the first other state whose pooled law passes the chi-square test `_is_same_law`, or
to a new state, and keeps only the histories of the longest length. `_determinize` splits every state by the
signature of `_successors`, the state of the suffix `(*history[1:], symbol)` on every emitted symbol, until no state
splits. `stationary` is the pooled count of each state over the total, and `_transitions` takes the most common
successor.

The suffix drops the oldest symbol, so a history whose state is fixed only by a symbol older than `max_length`, the
`0^L` of the even process, gets its own law and keeps a self-loop on 0, and every history that reaches it on a 0 is
split from the histories that reach the odd state.

## Goals / Non-Goals

**Goals:**
- The two causal states of the even process for every `max_length` of 2 or more, and the unchanged machines of
  synchronizing processes.
- No new setting: the synchronization test uses `alpha`, as the homogeneity test does.

**Non-Goals:**
- Machines of processes that never synchronize, such as the simple nonunifilar source, whose ε-machine has infinitely
  many states. They keep the result of the current method.
- Bayesian structural inference (Strelioff and Crutchfield 2014), which enumerates candidate machines.

## Decisions

- **Synchronizing histories.** A history `h` of the longest length `L` synchronizes when every older extension
  `(a, *h)` observed at length `L + 1` passes `_is_same_law` against the pooled law of the state of `h`. The test reads
  one more past symbol than the states, as CSSR's homogenization reads one more than its suffixes (Shalizi and
  Klinkner 2004). Histories that do not synchronize are removed from their states, and states left empty are dropped,
  the transient states of the issue. The alternative of merging `0^L` into the nearest state by its law was rejected:
  its law is a mixture of both parities and matches neither, so a merge would bias the laws of the state it joins.
- **Transitions through longer words.** The successor of `h` on symbol `s` is the state of `(*h[1:], s)` when that
  history synchronizes. Otherwise it is the kept state whose pooled law passes `_is_same_law` against the counts after
  the word `(*h, s)`, a history of length `L + 1`, or `-1` when the word is unseen or matches none. For the even
  process `100` on 0 reaches the odd state through `1000`, as `001` does through `010`.
- **Stationary law of the machine.** `stationary` becomes the left eigenvector of eigenvalue 1 of the matrix of the
  reconstructed chain, `T_ij = sum_s P(s | i) [succ(i, s) = j]`, normalized to sum 1, computed with `np.linalg.eig`,
  since the pooled counts lose the mass of the dropped histories. For synchronizing processes the two agree within
  sampling error.
- **Fallback.** When no history synchronizes, `epsilon_machine` keeps the states of `_homogenize` and the current
  successors, so every series still gets a machine.
- **Longest history.** The histories are counted up to `max_length + 1`, so `AnalysisError` is raised unless
  `max_length + 1` is shorter than the series, with the message naming the new bound.
- **Libraries surveyed.** No maintained Python package reconstructs ε-machines: `cmpy` on PyPI (0.2, 2015) is an
  unrelated directory-comparison tool, the computational-mechanics `cmpy` of Crutchfield's group is not on PyPI, and
  `transCSSR` and the C++ `CSSR` are not published packages. `dit` 2.3 measures distributions and does not reconstruct
  machines. So the fix stays in the in-house reconstruction.
- **Placement.** Step 2: a core analysis in `core/analysis/_computational_mechanics.py`. Domains: cellular automata,
  neural spike trains, texts, and hidden Markov sources.

## Risks / Trade-offs

- [A false rejection of the synchronization test at level `alpha` drops a genuine history] → With `alpha = 0.001`
  the prototype keeps every history of the golden mean, the coin, and the period-three sequence. A test asserts it on
  the Markov source of the gallery as well.
- [Longer counts need longer series] → The bound moves by one symbol, and the docstring keeps the advice that
  `max_length` stay well below the logarithm of the series length.
