"""
# Koopman model predictive control

Three nonlinear plants follow a reference they would miss on their own. The controller knows no equation of a plant.
It lifts the states to monomials, predicts with a linear surrogate fitted to runs under a random input, and solves a
bounded least-squares problem at every sample. The primary view shows the forced Duffing oscillator tracking `-sin(t)`.
"""

# %%
# The factory identifies a linear system by `identify(runs, method='dmd')`, with the dictionary `PolynomialFeatures(3)`
# and the input `input.u`, from 100 runs of 1000 samples each under a random binary input, as the review of Brunton
# et al. does. The system then nests the
# controller, whose update steps once per sample, and the plant, whose rates run in continuous time, and
# `CoSimulationSolver` holds the input between samples. One time unit of a run is one sample, 0.1 time units of the
# Duffing oscillator.

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from skcomplex.core.engine.viz import RerunObserver
from skcomplex.systems.engineering.control import KoopmanModelPredictiveControlSystem

SYSTEM = 'koopman_model_predictive_control'

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/tracking', name='output and reference', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = KoopmanModelPredictiveControlSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201.0))
time = [rr.TimeColumn('sim_time', duration=trajectory.times)]
for name, values, color in (
    ('output', trajectory.get_values('plant/state.y'), (31, 119, 180)),
    ('reference', trajectory.get_values('reference'), (214, 39, 40)),
):
    observer.recording_.log(f'tracking/{name}', rr.SeriesLines(colors=[color], names=name), static=True)
    observer.recording_.send_columns(f'tracking/{name}', indexes=time, columns=rr.Scalars.columns(scalars=values))
observer.recording_.flush()


# %%
# Controlled against uncontrolled
# -------------------------------
# For each plant the controlled output should stay closer to the reference than the output under no input. The surrogate
# predicts over the horizon of the review of Brunton et al. and misses what its monomials cannot express, so the
# comparison is against the uncontrolled plant and not against a bound on the error.


def tracked(plant, *, controlled):
    """Return the times, the output, the reference, and the mean squared error of a run of a plant."""
    until = 300.0 if plant == 'motor' else 150.0
    system = KoopmanModelPredictiveControlSystem(
        plant=plant,
        controlled=controlled,
        n_runs=20,
        duration=200,
        random_state=0,
    )
    found = system.prepare().simulate(horizon=np.arange(until + 1))
    output, reference = found.get_values('plant/state.y'), found.get_values('reference')
    return found.times, output, reference, np.mean((output - reference) ** 2)


fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, plant in zip(axes, ('duffing', 'van_der_pol', 'motor'), strict=True):
    times, output, reference, error = tracked(plant, controlled=True)
    _, free, _, free_error = tracked(plant, controlled=False)
    ax.plot(times, reference, color='0.5', linestyle='--', label='reference')
    ax.plot(times, output, label=f'controlled, MSE {error:.3g}')
    # The motor without input settles far below the range of the panel, so the panel reports only its error.
    label = f'no input, MSE {free_error:.3g}'
    if plant == 'motor':
        ax.plot([], [], color='tab:orange', linewidth=0.8, label=label)
    else:
        ax.plot(times, free, color='tab:orange', linewidth=0.8, label=label)
    ax.set_title(plant.replace('_', ' '))
    ax.set_xlabel('samples')
    ax.set_ylabel('output')
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
