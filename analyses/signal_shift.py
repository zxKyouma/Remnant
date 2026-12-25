"""Shift of the ALM signal toward the side of the previous lick (Figure 5F, Table S2, Note S5).

Needs the results of analyses/single_trial_scores.py.
"""

import argparse

import numpy as np

from remnant import choices, report, resampling, sessions, signal_lean, single_trials

SHUFFLES = 1000
SHUFFLE_SEED = 68
REGRESSORS = {
    "instructed side": signal_lean.INSTRUCTED_SIDE,
    "previous lick": signal_lean.PREVIOUS_LICK,
    "later licks": signal_lean.LATER_LICKS,
}


def load(group):
    scores = single_trials.load_group(sessions.recordings(group))
    recordings = [
        signal_lean.signal_trials(recording, scores[recording.name])
        for recording in choices.load_choices(group)
        if recording.name in scores
    ]
    return [recording for recording in recordings if recording is not None]


def main(group):
    recordings = load(group)
    mice = [recording.mouse for recording in recordings]
    draws = resampling.bootstrap_weights(mice)
    rng = np.random.default_rng(SHUFFLE_SEED)
    results = {
        "recordings and mice": [len(recordings), len(set(mice))],
        "silenced trials": int(sum(recording.silenced.sum() for recording in recordings)),
    }
    for window in ("before", "late"):
        lean = signal_lean.lean(recordings, window, draws)
        shift = signal_lean.shift(lean)
        shuffled = signal_lean.shuffled_shifts(recordings, window, SHUFFLES, rng)
        for j, condition in enumerate(("control", "both silenced")):
            for name, column in REGRESSORS.items():
                results[f"{window}, {name}, {condition}"] = resampling.summary(lean[j, :, column])
        results[f"{window}, shift"] = resampling.summary(shift)
        results[f"{window}, shift beyond a weakened control lean"] = resampling.summary(
            signal_lean.shift_beyond_weakening(lean)
        )
        results[f"{window}, p of the shift, light labels shuffled"] = [
            float(1 + (shuffled >= shift[0]).sum()) / (1 + SHUFFLES),
            SHUFFLES,
        ]
    for name, with_signal in (("without", False), ("with", True)):
        weights = signal_lean.weights_on_lick(recordings, draws, with_signal)
        results[f"increase in the weight of the previous lick, {name} the signal"] = (
            resampling.summary(signal_lean.shift(weights))
        )
    report.save("signal_shift", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
