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
- Each worker loads the configuration once and runs its examples one after the other, as the serial pass does, with
  an equal share of the threads, so the workers do not oversubscribe the processors.
- The cache key is unchanged: a change to the core still reruns every example, now in parallel.
- The pages of the system catalog prepare each system once. Today the inventory check and the system pages each
  prepare a fresh system of every class, and preparing compiles a system and trains some of them, which takes most of
  the build outside the examples.

## Capabilities

### New Capabilities

### Modified Capabilities

- `model-gallery`: a build of every example runs the stale examples in parallel worker processes.

## Impact

`docs/gallery_conf.py`, `docs/gallery_hooks.py`, `docs/gallery_tools/` (a new module for the parallel pass),
`docs/generate_systems.py`, `docs/inventory_checks.py`, and `noxfile.py`.
On 8 CPUs the 23 stale examples of the sample build take 41 s on the default 4 workers instead of 212 s, so a
rebuild of every example takes about a quarter of the time. The rest of the site still takes about 11 minutes. No
library code changes.
