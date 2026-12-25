"""Main results with the hemisphere, cell type and quality labels of the authors (Note S9).

Labels exist for the first group only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import author_labels, config, report, resampling, sessions, shared_state

KINDS = {
    "all neurons": (),
    "good quality": ("good_quality",),
    "pyramidal": ("pyramidal",),
    "good quality and pyramidal": ("good_quality", "pyramidal"),
}
QUANTITIES = ("returned signal", "signal during the light", "shared fraction", "strength")


def with_labels(path, required):
    """A recording with the hemispheres of the authors and only neurons with `required` labels."""
    session = sessions.load(path)
    labels = author_labels.load_labels(session)
    chosen = np.ones(session.counts.shape[1], bool)
    for name in required:
        chosen &= labels[name]
    # Both are cached properties, so the values set here replace those found from the light.
    session.neurons = session.neurons[chosen[session.neurons]]
    session.in_right_hemisphere = labels["right_hemisphere"][session.neurons]
    return session


def neurons_in_agreement(path):
    """Number of neurons with the same hemisphere in both assignments, and of all neurons."""
    session = sessions.load(path)
    inferred = np.arange(session.counts.shape[1]) >= session.first_right_neuron
    same = inferred == author_labels.load_labels(session)["right_hemisphere"]
    return int(same.sum()), len(same)


def measure(path):
    measured = {
        kind: shared_state.measure(with_labels(path, required)) for kind, required in KINDS.items()
    }
    return neurons_in_agreement(path), measured


def pool(measured):
    mice = [m["mouse"] for m in measured]
    pooled = shared_state.pool(measured, resampling.bootstrap_weights(mice))
    return {"recordings, mice": [len(measured), len(set(mice))]} | {
        name: resampling.summary(pooled[name]) for name in QUANTITIES
    }


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as executor:
        agreement, measured = zip(*executor.map(measure, sessions.recordings(group)))
    same, neurons = np.array(agreement).T
    results = {
        "hemisphere, percent of neurons in agreement": float(100 * same.sum() / neurons.sum()),
        "hemisphere, neurons compared": int(neurons.sum()),
        "hemisphere, lowest percent in one recording": float(100 * (same / neurons).min()),
    }
    for kind in KINDS:
        used = [m[kind] for m in measured if m[kind] is not None]
        results |= {f"{kind}, {name}": value for name, value in pool(used).items()}
    report.save("author_labels", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
