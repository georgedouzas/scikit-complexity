## 1. Work

- [ ] 1.1 Add the parallel pass to `docs/gallery_tools`: build the `GalleryScript` of every stale selected example and
      run `generate_file_md` on a spawn pool of `SKCOMPLEX_GALLERY_JOBS` workers, one example per process
- [ ] 1.2 Run the pass from `docs/gallery_conf.py` after `mark_stale`, and pass the number of workers through
      `nox -s docs` and `nox -s gallery`
- [ ] 1.3 Pin `mkdocs-gallery`, and test that the pass writes the page and checksum of an example and that the serial
      pass then skips it, and that a failing example is left to the serial pass

## 2. Verification

- [ ] 2.1 Time a full build of every example with 8 workers against the serial build, and run `nox -s checks`
- [ ] 2.2 Commit as a conventional `perf` commit
