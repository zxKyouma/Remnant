"""Firing during the light and late in the delay, silenced over control trials (Results)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from remnant import author_labels, config, firing, report, resampling, sessions


def measure(path):
    """Rates of all neurons and of neurons that the authors labeled as pyramidal."""
    session = sessions.load(path)
    if not session.is_large_enough():
        return None
    kinds = {"all neurons": session.neurons}
    if author_labels.has_labels(session):
        pyramidal = author_labels.load_labels(session)["pyramidal"]
        kinds["pyramidal neurons"] = session.neurons[pyramidal[session.neurons]]
    return {
        "mouse": session.mouse,
        "silenced_trials": len(session.trials(config.BOTH)),
        "neurons": {kind: len(neurons) for kind, neurons in kinds.items()},
        "rates": {
            kind: firing.control_and_silenced(session, neurons) for kind, neurons in kinds.items()
        },
    }


def pool(measured, kind):
    """Sample and ratios for one kind of neuron, over the recordings in which it was labeled."""
    used = [m for m in measured if kind in m["rates"]]
    mice = [m["mouse"] for m in used]
    weights = resampling.bootstrap_weights(mice)
    trials = [m["silenced_trials"] for m in used]
    neurons = sum(m["neurons"][kind] for m in used)
    results = {f"{kind}, recordings and mice": [neurons, len(used), len(set(mice))]}
    for window, name in (("late", "late in the delay"), ("light", "during the light")):
        ratio = firing.silenced_over_control(
            [m["rates"][kind][window] for m in used], trials, weights
        )
        results[f"{kind}, {name}"] = resampling.summary(ratio)
    return results


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as executor:
        measured = [m for m in executor.map(measure, sessions.recordings(group)) if m is not None]
    results = pool(measured, "all neurons")
    if any("pyramidal neurons" in m["rates"] for m in measured):
        results |= pool(measured, "pyramidal neurons")
    else:
        print(f"{author_labels.FILE.name} has no labels for this group: pyramidal neurons left out")
    report.save("firing_after_light", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
