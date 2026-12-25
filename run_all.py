"""Runs every analysis and draws every figure.

    python run_all.py             everything
    python run_all.py main        main dataset, both groups of mice
    python run_all.py second      second dataset
    python run_all.py figures     figures, from the saved results

REMNANT_WORKERS sets the number of processes (4 if it is not set).
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

BOTH_GROUPS = [
    "returned_state",
    "single_trial_scores",
    "performance",
    "previous_choice",
    "trial_order",
    "separation_over_time",
    "hemisphere_agreement",
    "shared_fraction_control",
    "strength_over_time",
    "signal_and_lick",
    "same_age_control",
    "performance_link",
    "correct_by_signal",
    "unchanged_pull",
    "firing_during_light",
    "signal_shift",
    "slow_changes",
    "second_implementation",
    "sample_sizes",
    "shuffle_tests",
    "single_trial_distribution",
    "mixtures",
    "state_model_fits",
    "graded_or_full",
]
"""In an order in which every analysis finds the results it needs."""
FIRST_GROUP = [
    "author_labels",
    "firing_after_light",
    "published_selectivity",
    "neuron_preference",
    "decoding_over_time",
    "signal_over_time",
    "trials_over_time",
    "population_path",
    "fewer_control_trials",
    "side_lean_simulation",
    "drifting_preference",
]
"""Analyses that the paper reports for the first group only."""
SECOND_DATASET = [
    ("kept_signal", "first"),
    ("kept_signal", "second"),
    ("kept_signal", "first", "--remove-jaw"),
    ("kept_signal", "second", "--remove-jaw"),
    ("second_dataset_choices", "first"),
    ("second_dataset_choices", "second"),
    ("second_dataset_choices", "all"),
]
FIGURES = [
    "brain_images",
    "figure1",
    "figure2",
    "figure3",
    "figure4",
    "figure5",
    "figure_s1",
    "figure_s2",
    "graphical_abstract",
]


def commands(part):
    main = [("analyses", name, group) for group in ("first", "second") for name in BOTH_GROUPS]
    main += [("analyses", name, "first") for name in FIRST_GROUP]
    second = [("analyses", *step) for step in SECOND_DATASET]
    figures = [("figures", name) for name in FIGURES]
    parts = {"main": main, "second": second, "figures": figures}
    return parts[part] if part else main + second + figures


def main(part):
    steps = commands(part)
    for number, (folder, name, *options) in enumerate(steps, 1):
        start = time.time()
        print(f"\n[{number}/{len(steps)}] {name} {' '.join(options)}", flush=True)
        subprocess.run(
            [sys.executable, HERE / folder / f"{name}.py", *options], check=True, cwd=HERE
        )
        print(f"  {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("part", nargs="?", choices=["main", "second", "figures"])
    main(parser.parse_args().part)
