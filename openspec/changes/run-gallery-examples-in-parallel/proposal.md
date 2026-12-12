## Why

A build of every gallery example takes about an hour on a laptop, even for a small change. The cache key of an
example includes the whole core package, so any change to `skcomplex.core` makes all of the roughly 700 examples
stale, and `mkdocs-gallery` then runs them one after the other in the process of the build. Long builds in one process
also slow down as they go: an example that runs in 13 s alone took 69 s near the end of a full build.

## What Changes

- The documentation build runs the stale examples in a pool of worker processes before `mkdocs-gallery` walks the
  galleries. Each worker writes the page, the images, the screenshot, and the checksum of its example, so the serial
  pass of `mkdocs-gallery` finds every example up to date and only assembles the gallery indexes.
- The number of workers is `SKCOMPLEX_GALLERY_JOBS`, half the CPUs by default, and `nox -s docs -- build` and
  `nox -s gallery` pass it through. One worker keeps the old serial behaviour.
- Each example runs in a fresh process of the pool, one example per process, so leaked threads, caches, and memory
  of earlier examples no longer slow down later ones, and the budget of an example measures that example alone.
- The cache key is unchanged: a change to the core still reruns every example, now in parallel.

## Capabilities

### New Capabilities

### Modified Capabilities

- `model-gallery`: a build of every example runs the stale examples in parallel worker processes.

## Impact

`docs/gallery_conf.py`, `docs/gallery_tools/` (a new module for the parallel pass and its tests), and `noxfile.py`.
With 8 workers a full rebuild should take about 8 minutes instead of an hour. No library code changes.
