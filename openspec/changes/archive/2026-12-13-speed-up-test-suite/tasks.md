## 1. Work

- [x] 1.1 Record the durations of the whole default run with `--durations=0` on an idle machine
- [x] 1.2 Shrink the slowest docstring examples, which the default run cannot skip, where a smaller case checks the same
      behaviour
- [x] 1.3 Mark every remaining test over 10 seconds `slow`, and run one system of each subfield in the default run of
      the tests over every system, `test_observables.py` and the catalog
- [x] 1.4 Remove wall-clock assertions from correctness tests, and move real speed checks under `benchmark`
- [x] 1.5 Add the convention check for timing assertions outside `slow` and `benchmark`
- [x] 1.6 Check the default run meets the budget, and write the budget in the contributing docs
