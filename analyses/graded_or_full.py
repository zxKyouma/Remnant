"""Is the returned state graded, or full on some trials and absent or wrong on the others?

Needs the fits of state_model_fits.py. Gives the values of Figures 3E and 3F and Table S2.
"""

import argparse

import numpy as np

from remnant import config, model_comparison, report, resampling, sessions

MODELS = ("full or absent", "full, wrong or absent")
NULL_DRAWS = 1000
NULL_SEED = 5


def load_fits(group):
    folder = config.RESULTS / "state_model_fits"
    paths = [folder / f"{path.stem}.npz" for path in sessions.recordings(group)]
    loaded = [dict(np.load(path)) for path in paths if path.exists()]
    if not loaded:
        raise FileNotFoundError(f"No fits in {folder}. Run analyses/state_model_fits.py first.")
    return {key: np.array([fits[key] for fits in loaded]) for key in loaded[0]}


def compare_with_simulations(fits, rng):
    """Recorded differences, and those expected if a full-state or the graded model were true."""
    mice = fits["mouse"]
    draws = resampling.bootstrap_weights(mice, seed=rng)
    recorded = draws @ fits["silenced"]
    if_true = model_comparison.random_totals(
        np.stack([fits[f"simulated {model}"][:, :, i] for i, model in enumerate(MODELS)], 2),
        model_comparison.INTERVAL_DRAWS,
        rng,
    )
    results = {}
    for i, model in enumerate(MODELS):
        # The mean and the interval come from separate draws.
        mean, interval = (
            model_comparison.random_totals(
                fits["simulated graded"], model_comparison.INTERVAL_DRAWS, rng
            )[:, i]
            for _ in range(2)
        )
        results |= {
            model: resampling.summary(recorded[:, i]),
            f"{model}, simulated from this model": model_comparison.summary_of_totals(
                if_true[:, i]
            ),
            f"{model}, simulated from the graded model": model_comparison.summary_of_totals(
                interval, mean.mean()
            ),
            f"{model}, mice favoring the graded model": model_comparison.mice_favoring_graded(
                fits["silenced"][:, i], mice
            ),
        }
    results["full or absent, control trials"] = resampling.summary(draws @ fits["control"][:, 0])
    return results


def compare_along_joint_axis(fits, rng):
    readable = ~np.isnan(fits["joint axis"][:, 0])
    draws = resampling.bootstrap_weights(fits["mouse"][readable], seed=rng)
    totals = draws @ fits["joint axis"][readable]
    results = {"recordings, joint axis": int(readable.sum())}
    for i, model in enumerate(MODELS):
        results[f"{model}, joint axis"] = resampling.summary(totals[:, i])
    return results


def main(group):
    fits = load_fits(group)
    mice = np.unique(fits["mouse"])
    rng = np.random.default_rng(0)
    results = {
        "recordings and mice": [len(fits["mouse"]), len(mice)],
        "silenced trials": int(fits["trials"].sum()),
    }
    results |= compare_with_simulations(fits, rng)
    results |= compare_along_joint_axis(fits, rng)

    rng = np.random.default_rng(NULL_SEED)
    simulated_totals = []
    for i, model in enumerate(MODELS):
        simulated = fits[f"simulated {model}"][:, :, [i]]
        totals = model_comparison.random_totals(simulated, NULL_DRAWS, rng)[:, 0]
        p = model_comparison.p_value(results[model]["value"], totals)
        results[f"{model}, p and simulated datasets"] = [p, NULL_DRAWS]
        simulated_totals.append(totals)
    report.save("graded_or_full", group, results)
    of_mouse = np.array([fits["mouse"] == mouse for mouse in mice])
    np.savez(
        config.RESULTS / f"graded_or_full_{group}.npz",
        simulated_totals=simulated_totals,
        mouse=mice,
        difference_of_mouse=of_mouse @ fits["silenced"],
        trials_of_mouse=of_mouse @ fits["trials"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
