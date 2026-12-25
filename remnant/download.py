"""Downloads what the analyses need and saves it as small files.

    python -m remnant.download main      dandiset 000894, both groups of mice (about 0.2 GB)
    python -m remnant.download second    dandiset 000363, second dataset (about 0.5 GB)
    python -m remnant.download atlas     surface of the mouse brain, Allen CCFv3 (7 MB)

Only spike times, trial tables and, in the second dataset, the jaw are read. Recordings that are
already in the data folder are skipped, so an interrupted download can be started again.
"""

import argparse
import json
import os

import numpy as np

from . import areas, atlas, config, kept_signal, second_dataset
from .remote import RemoteNWB, list_files

MAIN = ("000894", "draft")
SECOND = ("000363", "0.230822.0128")

MAIN_COLUMNS = (
    "HitL",
    "HitR",
    "ErrL",
    "ErrR",
    "NoLickL",
    "NoLickR",
    "LickEarly",
    "StimTrials",
    "PhotostimulationType",
    "PoleInTime",
    "PoleOutTime",
    "CueTime",
    "start_time",
)
GO_EDGES = np.arange(-3.0, 4.0 + 1e-9, 0.05)
SITE_CODE = {("L",): config.LEFT, ("R",): config.RIGHT, ("L", "R"): config.BOTH}
OTHER_SITE = 9
"""Light on another area than ALM. These trials are not used."""
GAP_TO_SKIP = 60_000
LARGEST_READ = 12_000_000
"""Spikes. Neurons close to each other in the file are read together, up to this size."""


def main_name(path):
    name = path.split("/")[1].split("_ecephys")[0]
    return name.replace("sub-BAYLOR", "").replace("_ses-", "_")


def second_name(path):
    return path.split("/")[1].split("_behav")[0]


def read_main(nwb):
    """10 ms spike counts from 2.0 s before to 2.6 s after delay onset, and the trial table."""
    trials = nwb.h5["intervals/trials"]
    table = {key: trials[key][:] for key in MAIN_COLUMNS}
    keep = np.flatnonzero(trials["GoodTrials"][:].astype(bool) & np.isfinite(table["PoleOutTime"]))
    table = {key: values[keep] for key, values in table.items()}
    delay_onset = table["start_time"] + table["PoleOutTime"]
    spikes = nwb.read("units/spike_times")
    ends = np.r_[0, nwb.read("units/spike_times_index").astype(int)]
    bins = round((config.LAST_BIN - config.FIRST_BIN) / config.BIN)
    counts = np.zeros((len(keep), len(ends) - 1, bins), np.uint8)
    first, last = np.zeros(len(ends) - 1), np.zeros(len(ends) - 1)
    for neuron in range(len(ends) - 1):
        own = np.sort(spikes[ends[neuron] : ends[neuron + 1]])
        if len(own) == 0:
            continue
        first[neuron], last[neuron] = own[0], own[-1]
        for trial, onset in enumerate(delay_onset):
            limits = np.searchsorted(own, (onset + config.FIRST_BIN, onset + config.LAST_BIN))
            relative = own[slice(*limits)] - onset
            histogram = np.histogram(relative, bins, (config.FIRST_BIN, config.LAST_BIN))[0]
            counts[trial, neuron] = np.minimum(histogram, 255)
    return {"C": counts, "first": first, "last": last, "a0": delay_onset, **table}


def read_trials(nwb):
    """Trial table of the second dataset and the time of the Go cue on each trial."""
    trials, events = nwb.h5["intervals/trials"], nwb.h5["acquisition/BehavioralEvents"]
    start = trials["start_time"][()].astype(float)
    stop = trials["stop_time"][()].astype(float)
    cues = events["go_start_times/timestamps"][()]
    go = np.array(
        [next(iter(cues[(cues >= a) & (cues <= b + 0.01)]), np.nan) for a, b in zip(start, stop)]
    )
    light = np.zeros(len(start), np.int16)
    onset, duration = np.full(len(start), np.nan), np.full(len(start), np.nan)
    if "photostim_start_times" in events and len(events["photostim_start_times/timestamps"]):
        on = events["photostim_start_times/timestamps"][()]
        off = events["photostim_stop_times/timestamps"][()]
        site = events["photostim_start_times/control"][()].astype(int)
        code = {}
        for name, group in nwb.h5["general/optogenetics"].items():
            spots = json.loads(group["location"][()].decode())
            sides = {"L" if float(spot["ml_location"]) < 0 else "R" for spot in spots}
            on_alm = all(spot["brain_area"] == "ALM" for spot in spots)
            number = int(name.split("_")[-1])
            code[number] = SITE_CODE[tuple(sorted(sides))] if on_alm else OTHER_SITE
        trial = np.searchsorted(start, on, "right") - 1
        light[trial] = [code[s] for s in site]
        onset[trial] = on - go[trial]
        duration[trial] = off - on
    table = {
        "instructed_right": nwb.text("intervals/trials/trial_instruction") == "right",
        "outcome": nwb.text("intervals/trials/outcome"),
        "early": nwb.text("intervals/trials/early_lick") == "early",
        "auto_water": nwb.text("intervals/trials/auto_water") == "1",
        "free_water": nwb.text("intervals/trials/free_water") == "1",
        "light": light,
        "light_onset": onset,
        "light_duration": duration,
    }
    return table, go


def probe_target(location):
    """The area a probe was aimed at, from the location text of an electrode."""
    if "{" not in location:
        return location
    return json.loads(location.replace("b'", "").strip("'")).get("brain_regions", "")


def read_units(nwb, wanted):
    """Annotation, probe target and position of the good units in the `wanted` groups of areas."""
    good = np.flatnonzero(nwb.text("units/classification") == "good")
    annotation = nwb.text("units/anno_name")[good]
    last_electrode = nwb.h5["units/electrodes_index"][()].astype(int)[good] - 1
    electrode = nwb.h5["units/electrodes"][()][last_electrode]
    table = "general/extracellular_ephys/electrodes"
    location = nwb.text(f"{table}/location")[electrode]
    target = np.array([probe_target(text) for text in location])
    position = np.column_stack([nwb.h5[f"{table}/{axis}"][()][electrode] for axis in "xyz"])
    if wanted is not None:
        keep = [areas.group_of(a, t) in wanted for a, t in zip(annotation, target)]
        good, annotation, target = good[keep], annotation[keep], target[keep]
        position = position[keep]
    return good, {
        "annotation": annotation,
        "target": target,
        "position": position.astype(np.float32),
    }


def neighbors(units, ends):
    """Lists of units whose spikes lie close together in the file."""
    together = [[units[0]]]
    for unit in units[1:]:
        gap = ends[unit] - ends[together[-1][-1] + 1]
        size = ends[unit + 1] - ends[together[-1][0]]
        if gap < GAP_TO_SKIP and size < LARGEST_READ:
            together[-1].append(unit)
        else:
            together.append([unit])
    return together


def count_around_go(nwb, units, go):
    """50 ms spike counts from 3 s before to 4 s after the Go cue."""
    ends = np.r_[0, nwb.h5["units/spike_times_index"][()].astype(int)]
    counts = np.zeros((len(go), len(units), len(GO_EDGES) - 1), np.uint8)
    trials = np.flatnonzero(np.isfinite(go))
    edges = go[trials][:, None] + GO_EDGES
    column = {unit: i for i, unit in enumerate(units)}
    for together in neighbors(units, ends):
        offset = ends[together[0]]
        spikes = nwb.read("units/spike_times", offset, ends[together[-1] + 1])
        for unit in together:
            own = spikes[ends[unit] - offset : ends[unit + 1] - offset]
            until = np.searchsorted(own, edges.ravel()).reshape(edges.shape)
            counts[trials, column[unit]] = np.minimum(np.diff(until, axis=1), 255)
    return counts


def jaw_around_go(nwb, go):
    """Average and standard deviation of the tracked jaw in each 50 ms bin, or None."""
    series = nwb.h5["acquisition"].get("BehavioralTimeSeries", {})
    tracks = []
    for name in series:
        if "Jaw" not in name:
            continue
        time = nwb.read(f"acquisition/BehavioralTimeSeries/{name}/timestamps")
        data = nwb.read(f"acquisition/BehavioralTimeSeries/{name}/data")
        data = data.reshape(len(data), -1)
        size = data.shape[1]
        track = np.full((len(go), len(GO_EDGES) - 1, 2 * size), np.nan, np.float32)
        for trial in np.flatnonzero(np.isfinite(go)):
            frame = np.searchsorted(time, go[trial] + GO_EDGES)
            for i, (a, b) in enumerate(zip(frame[:-1], frame[1:])):
                if b - a > 3:
                    track[trial, i, :size] = data[a:b].mean(0)
                    track[trial, i, size:] = data[a:b].std(0)
        tracks.append(track)
    return np.concatenate(tracks, 2) if tracks else None


def enough_for_kept_signal(table, annotation, target):
    """Whether a recording of the second 14 mice has the trials and neurons for Note S8."""
    usable = (table["outcome"] != "ignore") & ~(
        table["early"] | table["auto_water"] | table["free_water"]
    )
    silenced = usable & (table["light"] == config.BOTH)
    correct = usable & (table["light"] == config.CONTROL) & (table["outcome"] == "hit")
    right = table["instructed_right"]
    group = np.array([areas.group_of(a, t) for a, t in zip(annotation, target)])
    return (
        max((group == area).sum() for area in ("Midbrain", "ALM")) >= kept_signal.NEURONS
        and silenced.sum() >= kept_signal.MIN_SILENCED
        and min((silenced & right).sum(), (silenced & ~right).sum())
        >= kept_signal.MIN_SILENCED_PER_SIDE
        and min((correct & right).sum(), (correct & ~right).sum())
        >= kept_signal.MIN_CONTROL_CORRECT_PER_SIDE
    )


def save(path, compress, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part.npz")
    (np.savez_compressed if compress else np.savez)(partial, **arrays)
    os.replace(partial, path)
    print(f"saved {path.name}, {path.stat().st_size / 1e6:.1f} MB", flush=True)


def download_main(only=None):
    for file in list_files(*MAIN):
        name = main_name(file["path"])
        path = config.MAIN_RECORDINGS / f"{name}.npz"
        if path.exists() or (only and name != only):
            continue
        with RemoteNWB(file) as nwb:
            save(path, True, **read_main(nwb))


def download_second(only=None):
    group_of_mouse = second_dataset.groups()
    for file in list_files(*SECOND):
        name = second_name(file["path"])
        trials_path = second_dataset.FOLDER / "trials" / f"{name}.npz"
        units_path = second_dataset.FOLDER / "units" / f"{name}.npz"
        if trials_path.exists() or (only and name != only):
            continue
        first = group_of_mouse[name.split("_")[0]] == "first"
        with RemoteNWB(file) as nwb:
            table, go = read_trials(nwb)
            units, described = read_units(nwb, None if first else ("Midbrain", "ALM"))
            enough = first or enough_for_kept_signal(
                table, described["annotation"], described["target"]
            )
            if len(units) and enough:
                jaw = jaw_around_go(nwb, go)
                save(
                    units_path,
                    True,
                    **table,
                    **described,
                    **({} if jaw is None else {"jaw": jaw}),
                    counts=count_around_go(nwb, units, go),
                    edges=GO_EDGES,
                )
        save(trials_path, True, **table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=["main", "second", "atlas"])
    parser.add_argument(
        "--recording", help="download only this recording, for example GC13_20180425"
    )
    arguments = parser.parse_args()
    if arguments.dataset == "main":
        download_main(arguments.recording)
    elif arguments.dataset == "second":
        download_second(arguments.recording)
    else:
        atlas.download_brain_surface()
