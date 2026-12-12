## Context

`mkdocs-gallery` 0.10.4 calls `generate_file_md(script)` for every script of a gallery, in order, in the build
process. That function skips a script whose checksum file matches its source, and otherwise executes it, scrapes its
images, and writes its Markdown page and its checksum. `GalleryBuild.mark_stale` already removes the checksum of an
example whose screenshot cache key changed, so the set of stale examples is known before the galleries are walked.
`gallery_tools run` already runs examples on a process pool, but only to fill the screenshot cache; the build then
runs them again.

## Decisions

- **Pre-pass in the configuration.** `docs/gallery_conf.py`, which `mkdocs-gallery` loads before it walks the
  galleries, runs the parallel pass after `mark_stale`. A worker builds the `GalleryScript` of its example from the
  same configuration and calls `generate_file_md` on it, so the pages are exactly those of the serial build.
- **One example per process.** The pool uses the spawn context and `max_tasks_per_child=1`, so every example starts
  from a fresh interpreter, as `gallery_tools run` already does. The cost is one import of the package per example,
  about 3 s, which the parallelism repays.
- **Errors stay where they were.** A worker that fails leaves the checksum unwritten, so the serial pass runs that
  example again in the build process and reports its error as today. A failing example costs one extra run, and the
  error messages and the strict build do not change.
- **Rejected: narrower cache keys.** Keying an example on the core modules it imports would rerun fewer examples, but
  nearly every example imports the engine, so it would save little and could miss real changes to screenshots.
- **Rejected: sharded builds.** Running one `properdocs build` per shard of examples would rebuild the whole site in
  every shard, and the shards would race on the gallery indexes.

## Risks / Trade-offs

- The pre-pass depends on the internal `GalleryScript` and `generate_file_md` of `mkdocs-gallery`, so the version of
  `mkdocs-gallery` is pinned, and a test builds one example page through the pre-pass to catch an upgrade that breaks
  it.
- Memory grows with the number of workers; heavy examples may need fewer workers on a small machine.
