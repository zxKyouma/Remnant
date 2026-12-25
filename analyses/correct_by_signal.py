"""Signal on correct and error trials, and percent correct by signal (Figures 4A and 4B)."""

import argparse

import numpy as np

from remnant import config, correct_by_signal, report, resampling, sessions, single_trials

DRAWS = 3000
CONDITIONS = {"control": config.CONTROL, "silenced": config.BOTH}


def main(group):
    recordings = list(single_trials.load_group(sessions.recordings(group)).values())
    mice = np.array([scores["mouse"] for scores in recordings])
    names = np.unique(mice)
    draws = resampling.bootstrap_weights(mice, DRAWS)
    own_recordings = (mice == names[:, None]).astype(float)

    results = {"recordings": len(recordings), "mice": len(names)}
    signals = {}
    for condition, light in CONDITIONS.items():
        counts = np.array([correct_by_signal.counts(scores, light) for scores in recordings])
        percent = correct_by_signal.percent(counts, draws)
        of_each_mouse = correct_by_signal.percent(counts, own_recordings)
        results[f"percent correct by fifth, {condition}"] = [
            resampling.summary(values) for values in percent.T
        ]
        results[f"percent correct by fifth of each mouse, {condition}"] = {
            str(name): values.tolist() for name, values in zip(names, of_each_mouse)
        }
        for outcome, correct in (("correct", True), ("error", False)):
            signals[f"{condition}, {outcome}"] = np.concatenate(
                [
                    correct_by_signal.signal_toward_instructed(scores)[
                        (scores["light"] == light) & (scores["correct"] == correct)
                    ]
                    for scores in recordings
                ]
            )
    report.save("correct_by_signal", group, results)
    np.savez(config.RESULTS / f"correct_by_signal_{group}.npz", **signals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
