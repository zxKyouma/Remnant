"""Average path of the population through the trial (graphical abstract)."""

import argparse

import numpy as np

from remnant import config, paths, report, sessions

SEEDS = (100, 101, 102)


def main(group):
    # The recordings take turns with three generators, which sets the random halves of the trials.
    generators = [np.random.default_rng(seed) for seed in SEEDS]
    measured, mice = [], set()
    for i, path in enumerate(sessions.recordings(group)):
        session = sessions.load(path)
        rates = paths.average_rates(session, generators[i % len(generators)])
        if rates is not None:
            measured.append(rates)
            mice.add(session.mouse)
    time, control, silenced = paths.paths(np.concatenate(measured))
    report.save(
        "population_path",
        group,
        {
            "neurons, recordings and mice": [
                sum(len(rates) for rates in measured),
                len(measured),
                len(mice),
            ],
        },
    )
    np.savez_compressed(
        config.RESULTS / f"population_path_{group}.npz",
        time=time,
        control=control,
        silenced=silenced,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
