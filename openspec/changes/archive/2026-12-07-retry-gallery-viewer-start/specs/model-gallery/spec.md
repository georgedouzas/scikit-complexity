## ADDED Requirements

### Requirement: The native capture survives a viewer that exits early
The native capture SHALL restart a headless viewer that exits before it answers, on a new free port, up to three
attempts, and SHALL wait up to 60 seconds for each to answer. When no attempt answers, the error SHALL give the exit code
or the timeout, the number of attempts, and the last lines of the viewer's log.

#### Scenario: A viewer that loses its port
- **WHEN** the first viewer exits at once because another process took its port
- **THEN** the capture starts a viewer on a new port and the example gets its screenshot

#### Scenario: A viewer that never starts
- **WHEN** every attempt exits with an error
- **THEN** the capture raises a `GalleryError` that gives the exit code, the three attempts, and the end of the log
