"""Percent correct and numbers of trials for each kind of light (Figure 1B, Table S2)."""

import argparse

import numpy as np

from remnant import choices, config, report, resampling

LIGHT = {
    "control": config.CONTROL,
    "left silenced": config.LEFT,
    "right silenced": config.RIGHT,
    "both silenced": config.BOTH,
}


def main(group):
    recordings = choices.load_choices(group)
    mice = choices.mice(recordings)
    draws = resampling.bootstrap_weights(mice)
    names, own_recordings = choices.each_mouse(recordings)
    percent_of_mice = []
    results = {"recordings and mice": [len(recordings), len(set(mice))]}
    for name, light in LIGHT.items():

        def with_light(recording, light=light):
            return recording.included & (recording.light == light)

        percent = choices.percent(recordings, draws, lambda r: r.correct, with_light)
        results[f"trials, {name}"] = int(sum(with_light(r).sum() for r in recordings))
        results[f"percent correct, {name}"] = resampling.summary(percent)
        percent_of_mice.append(
            choices.percent(recordings, own_recordings, lambda r: r.correct, with_light)
        )
    # Each mouse: control, left, right and both silenced.
    results["percent correct of each mouse"] = {
        str(mouse): values.tolist() for mouse, values in zip(names, np.transpose(percent_of_mice))
    }
    report.save("performance", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
