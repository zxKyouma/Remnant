"""Side preference of single neurons (Figures 1C, 1D and S1A)."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter1d

from remnant import config, neurons, report, resampling, sessions
from remnant.over_time import within


def measure(path):
    return neurons.side_preference(sessions.load(path))


def mouse(recording):
    return recording.split("_")[0]


def sample(recording):
    """Numbers of neurons, recordings and mice, from the recording of each neuron."""
    names = set(recording.tolist())
    return [len(recording), len(names), len({mouse(name) for name in names})]


def average_over_neurons(preference, recording, names, weights):
    """Average over the neurons of all recordings, one value for each row of `weights`."""
    total = np.array([preference[recording == name].sum() for name in names])
    count = np.array([(recording == name).sum() for name in names])
    return (weights @ total) / (weights @ count)


def examples(measured, recording, paths):
    """Spikes and rates of the example neurons, chosen among all neurons."""
    values = {
        key: np.concatenate([m[key] for m in measured]) for key in ("neuron", "rate", "late_t")
    }
    trials = np.concatenate([[m["silenced_trials"]] * len(m["neuron"]) for m in measured])
    mice = [mouse(name) for name in recording]
    chosen = neurons.choose_examples(mice, values["late_t"], values["rate"], trials)
    path = {p.stem: p for p in paths}
    rng = np.random.default_rng(1)
    shown = [
        neurons.example_neuron(sessions.load(path[recording[i]]), values["neuron"][i], rng)
        for i in chosen
    ]
    return np.array([s for s, _ in shown]), np.array([r for _, r in shown])


def main(group):
    paths = sessions.recordings(group)
    with ProcessPoolExecutor(config.WORKERS) as pool:
        measured = [m for m in pool.map(measure, paths) if m is not None]
    time = measured[0]["time"]
    recording = np.concatenate([[m["recording"]] * len(m["neuron"]) for m in measured])
    late_t = np.concatenate([m["late_t"] for m in measured])
    selective = np.abs(late_t) > neurons.SELECTIVE
    preference = {
        name: np.concatenate([m[name] for m in measured])[selective]
        for name in ("choosing", "control", "silenced")
    }

    late, light = (within(time, w) for w in (config.LATE_DELAY, neurons.LIGHT_WINDOW))
    late_control = preference["control"][:, late].mean(1)
    late_silenced = preference["silenced"][:, late].mean(1)
    in_light = preference["silenced"][:, light].mean(1)
    names = [m["recording"] for m in measured]
    own = recording[selective]
    weights = resampling.bootstrap_weights([mouse(name) for name in names])
    control, silenced, during = (
        average_over_neurons(values, own, names, weights)
        for values in (late_control, late_silenced, in_light)
    )
    report.save(
        "neuron_preference",
        group,
        {
            "neurons, recordings and mice": sample(recording),
            "side-selective neurons, recordings and mice": sample(own),
            "preference, control": resampling.summary(control),
            "preference, silenced": resampling.summary(silenced),
            "preference, share of control": resampling.summary(silenced / control),
            "preference during the light": resampling.summary(during),
            "percent of neurons with a smaller preference": 100
            * float(np.mean(late_silenced < late_control)),
        },
    )
    spikes, rates = examples(measured, recording, paths)
    order = neurons.order_by_onset(preference["choosing"], time)
    np.savez_compressed(
        config.RESULTS / f"neuron_preference_{group}.npz",
        time=time,
        control_smoothed=gaussian_filter1d(preference["control"][order], 1, axis=1),
        silenced_smoothed=gaussian_filter1d(preference["silenced"][order], 1, axis=1),
        late_control=late_control,
        late_silenced=late_silenced,
        example_spikes=spikes,
        example_rates=rates,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["first", "second"])
    main(parser.parse_args().group)
