## 1. Capture

- [x] 1.1 Write the viewer's stderr to `viewer.log` in its state directory, in `_start_viewer`
- [x] 1.2 Restart a viewer that exits before it answers on a new free port, up to `START_ATTEMPTS = 3`, in
      `NativeCapturer.__enter__`, and raise `STARTUP_SECONDS` to 60
- [x] 1.3 Give the exit code or the timeout, the attempts, and the tail of the log in the `GalleryError`
- [x] 1.4 Verify the viewer still starts and stops: a cold start took 15.1 seconds, later starts 1.7 and 0.9 seconds

## 2. Checks

- [x] 2.1 Run ruff, black, mypy and pydoclint on `docs/gallery_tools/_capture.py`, and the strict docs build
- [x] 2.2 Commit as a conventional `docs` commit referencing the issue
