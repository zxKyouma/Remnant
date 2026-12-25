"""Signal in each hemisphere on every control and silenced trial, used by most later analyses."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from remnant import config, report, sessions, single_trials


def score(path):
    scores = single_trials.score(sessions.load(path))
    if scores is None:
        return None
    single_trials.save_scores(path.stem, scores)
    return scores["mouse"], int(np.sum(scores["light"] == config.BOTH))


def main(group):
    with ProcessPoolExecutor(config.WORKERS) as pool:
        scored = [s for s in pool.map(score, sessions.recordings(group)) if s is not None]
    results = {
        "recordings": len(scored),
        "mice": len({mouse for mouse, _ in scored}),
        "silenced trials": sum(trials for _, trials in scored),
    }
    report.save("single_trial_scores", group, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
