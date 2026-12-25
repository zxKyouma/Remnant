"""Simulated mice that lean to one side without any influence of the previous choice (Figure S1B).

The paper uses the instructed sides, light and performance of the first group.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from remnant import choices, config, report
from remnant.side_lean import Lean, mice_with_lean, outcome

STUDIES_PER_LEAN = 60
BOOTSTRAPS = 400
LEANS = (
    Lean(drift=50, size=0.2, gain=1, steady=0),
    Lean(drift=50, size=0.2, gain=1, steady=0.7),
    Lean(drift=50, size=0.2, gain=1, steady=1.4),
    Lean(drift=5, size=0.2, gain=3.5, steady=0),
    Lean(drift=15, size=0.2, gain=3.5, steady=0),
    Lean(drift=50, size=0.2, gain=3.5, steady=0),
    Lean(drift=150, size=0.2, gain=3.5, steady=0),
    Lean(drift=50, size=0.2, gain=3.5, steady=0.7),
)
ONLY_STEADY_WHEN_SILENCED = (1, 2)


def study(recordings, numbers):
    lean, repeat = numbers
    simulated = mice_with_lean(recordings, LEANS[lean], seed=7000 * lean + repeat)
    return outcome(simulated, BOOTSTRAPS)


def main(group):
    recordings = choices.load_choices(group)
    numbers = [(lean, repeat) for lean in range(len(LEANS)) for repeat in range(STUDIES_PER_LEAN)]
    with ProcessPoolExecutor(config.WORKERS) as pool:
        outcomes = list(pool.map(partial(study, recordings), numbers, chunksize=6))

    met = [
        100
        * sum(outcomes[k].met for k in range(len(outcomes)) if numbers[k][0] == lean)
        / STUDIES_PER_LEAN
        for lean in range(len(LEANS))
    ]
    increases = [outcome.increase for outcome in outcomes]
    results = {
        "simulated studies": len(outcomes),
        "leans": [vars(lean) for lean in LEANS],
        "percent that met the criterion, each lean": met,
        "percent that met the criterion, highest": max(met),
        "percent that met the criterion, only a steady lean when silenced": max(
            met[lean] for lean in ONLY_STEADY_WHEN_SILENCED
        ),
        "largest increase": max(increases),
        "increases": increases,
    }
    report.save("side_lean_simulation", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
