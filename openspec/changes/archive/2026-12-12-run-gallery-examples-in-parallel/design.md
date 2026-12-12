## Context

`mkdocs-gallery` 0.10.4 calls `generate_file_md(script)` for every script of a gallery, in order, in the build
process. That function skips a script whose checksum file matches its source, and otherwise executes it, scrapes its
images, and writes its Markdown page and its checksum. `GalleryBuild.mark_stale` already removes the checksum of an
example whose screenshot cache key changed, so the set of stale examples is known before the galleries are walked.
`gallery_tools run` already runs examples on a process pool, but only to fill the screenshot cache; the build then
runs them again.

## Decisions

- **Pre-pass in a hook.** The `on_config` hook of `docs/gallery_hooks.py` runs after `mkdocs-gallery` parsed its
  configuration, which loads `docs/gallery_conf.py` and marks the stale examples, and before `on_pre_build` walks the
  galleries. A worker builds the `GalleryScript` of its example from the
  same configuration and calls `generate_file_md` on it, so the pages are exactly those of the serial build.
- **Workers run several examples.** The pool uses the spawn context, and each worker loads the configuration once
  and then runs examples one after the other, as the serial pass does in the build process. A fresh process per
  example cost one import of the package each, about 9 s, which ate most of the gain. Each worker gets an equal share
  of the threads (`NUMBA_NUM_THREADS`, `OMP_NUM_THREADS`), so the workers do not oversubscribe the processors.
- **Errors stay where they were.** `mkdocs-gallery` writes the checksum of an example even when it fails, with an
  error page. After the pool, the build removes the checksums of the pages that show an error, as `GalleryBuild.forget`
  already does at the end of a build, so the serial pass runs those examples again in the build process and reports
  their errors as today. A failing example costs one extra run, and the error messages and the strict build do not
  change. A worker that raises before it writes anything leaves its example stale, which the serial pass runs too.
- **One prepared system per class.** `inventory_checks.prepared_system` builds and prepares the system of a class once
  per build, and both the inventory check and the system pages read their tags, components, and equations from it.
  Preparing is idempotent, so the pages are unchanged.
- **Rejected: narrower cache keys.** Keying an example on the core modules it imports would rerun fewer examples, but
  nearly every example imports the engine, so it would save little and could miss real changes to screenshots.
- **Rejected: sharded builds.** Running one `properdocs build` per shard of examples would rebuild the whole site in
  every shard, and the shards would race on the gallery indexes.

## Risks / Trade-offs

- The pre-pass depends on the internal `GalleryScript` and `generate_file_md` of `mkdocs-gallery`, so `mkdocs-gallery` is
  pinned below the next minor release. Every documentation build with stale examples runs the pre-pass, so the strict
  build of the documentation workflow catches a pre-pass that breaks.
- Memory grows with the number of workers; heavy examples may need fewer workers on a small machine.
