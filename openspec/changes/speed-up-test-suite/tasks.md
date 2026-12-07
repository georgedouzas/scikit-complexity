## 1. Work

- [ ] 1.1 Record the durations of the whole default run with `--durations=0` on an idle machine
- [ ] 1.2 Shrink the slowest tests where a smaller case checks the same behaviour
- [ ] 1.3 Mark every remaining test over 10 seconds `slow`, and split `test_observables.py`
- [ ] 1.4 Remove wall-clock assertions from correctness tests, and move real speed checks under `benchmark`
- [ ] 1.5 Add the convention check for timing assertions outside `slow` and `benchmark`
- [ ] 1.6 Check the default run meets the budget, and write the budget in the contributing docs
