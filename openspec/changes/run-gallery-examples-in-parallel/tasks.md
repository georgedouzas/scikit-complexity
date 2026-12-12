## 1. Work

- [x] 1.1 Add the parallel pass to `docs/gallery_tools`: build the `GalleryScript` of every stale selected example and
      run `generate_file_md` on a spawn pool of `SKCOMPLEX_GALLERY_JOBS` workers, each worker loading the configuration once
- [x] 1.2 Run the pass from the `on_config` hook of `docs/gallery_hooks.py`, after `mark_stale`, and pass the number of workers through
      `nox -s docs` and `nox -s gallery`
- [x] 1.3 Pin `mkdocs-gallery`, and check that the pass writes the page and checksum of an example, that the serial
      pass then skips it, and that a failing example is left to the serial pass
- [x] 1.4 Prepare the system of each class once per build, shared by the inventory check and the system pages

## 2. Verification

- [x] 2.1 Time the sample build against the serial build (23 stale examples: 212 s serial, 41 s on 4 workers, 65 s on
      8 workers of 8 CPUs), check the pages match, and run the checks
- [x] 2.2 Commit as a conventional `perf` commit
