## Why

`RerunObserver` logs the value of every parameter at every logged frame, though most parameters never change during a
run. A coupling matrix of N by N is then written again at every frame: the recordings of the SK game, the evolutionary
SK game, and the Sherrington-Kirkpatrick spin glass grow to 106, 158, and 66 MB, against the gallery budget of 20 MB,
and every other system with a matrix parameter pays the same cost. The data is logged even when the blueprint shows no
parameter view.

## What Changes

- `RerunObserver` logs a parameter at the first logged frame and then only at a logged frame where its value differs
  from the value it last logged. A live change still appears from the frame after it, as before.
- The three gallery examples keep their full recorded runs, since their recordings fit the budget.

## Capabilities

### New Capabilities

### Modified Capabilities

- `rerun-visualization`: parameters are logged when they change, not at every frame.

## Impact

`src/skcomplex/core/engine/viz/_rerun.py`, its tests, and smaller recordings for every system with parameters.
