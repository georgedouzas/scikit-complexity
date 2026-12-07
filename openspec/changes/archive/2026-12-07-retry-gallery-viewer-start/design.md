## Context

`NativeCapturer.__enter__` in `docs/gallery_tools/_capture.py` starts `rerun --headless --port <port>` and polls
`ViewerClient.connect` until the viewer answers. It retried the connection, but not a viewer that had exited, and it
discarded the viewer's stderr.

## Decisions

- **Restart on exit, not on timeout.** An exit is cheap to retry on a new port. A timeout already waited the full
  deadline, so it fails at once with the reason.
- **Three attempts and 60 seconds.** A cold start measured 15 seconds, and later starts about 1 second. 60 seconds
  leaves room on a busy machine, and three attempts cover a lost port race without hiding a viewer that cannot start.
- **Keep the log in the state directory.** It is removed with the directory, so no file is left behind, and its tail
  goes into the error before the removal.

## Risks / Trade-offs

- A viewer that truly cannot start now fails after up to three attempts instead of one. Each failed attempt is fast when
  the viewer exits at once.
