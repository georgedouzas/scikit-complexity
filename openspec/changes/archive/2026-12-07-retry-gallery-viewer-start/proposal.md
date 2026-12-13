## Why

Closes #146. The strict docs build failed once on `plot_hypergraph_random_walk` with "The headless Rerun viewer did not start. Check
that a graphics adapter is available." The next build passed that example, so it is flaky, not broken. Two causes are
likely, and the message names neither:

- The viewer is started on a port that `_free_port` found free a moment before. If another process takes it first,
  the viewer exits at once, and the capture gives up without trying again.
- A cold start of the viewer took 15 seconds on this machine, against a deadline of 20 seconds, so a busy build can miss
  it. Later starts took about 1 second.

The viewer's output goes to `/dev/null`, so the error cannot say which.

## What Changes

- Restart a viewer that exits before it answers, on a new free port, up to three attempts.
- Raise the start deadline from 20 to 60 seconds.
- Write the viewer's warnings to a log in its state directory, and give the exit code (or the timeout) and the last
  lines of the log in the error.

## Capabilities

### Modified Capabilities

- `model-gallery`: the native capture restarts a viewer that exits early, and its error says why the viewer did not
  start.

## Impact

`docs/gallery_tools/_capture.py` only. No library code and no API changes.
