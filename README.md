<p align="center">
  <img src="docs/banner.png" alt="Average activity in both ALMs through the trial. On silenced trials the left and right paths collapse together while the light is on, then separate again, less than on control trials." width="100%">
</p>

This repository holds the code for

> **Short-term memory survives bilateral frontal silencing in a weakened form**<br>
> Zhen Xuen Brandon Low

It runs the analyses and draws the figures of the paper from public recordings.

## Overview

Mice felt a pole, waited 1.7 s, and then licked to the left or to the right. During the wait, neurons
in the anterior lateral motor cortex (ALM) carry the coming choice. In some trials, light silenced
ALM in both hemispheres for the first 0.8 s of the wait, and the difference between left and right
trials disappeared. We asked what comes back once the light is off.

<p align="center">
  <img src="docs/results.png" alt="Four panels: signal over time, signal in the two hemispheres on single trials, percent correct, and the weights of the instruction and the previous choice." width="100%">
</p>

- **The memory returns.** By the end of the wait, 38% of the left/right signal is back.
- **The two hemispheres agree.** On single trials, about 80% of the returned signal is shared between
  them, although both were silenced.
- **The memory itself is weaker.** It is about half as strong as normal. This fits the recordings
  better than a full memory on some trials and none on the others.
- **The previous choice gains influence.** Mice are correct on 64% of silenced trials, against 80%
  of control trials, and lean more on what they chose last.

The values are from the second group of 20 mice, which were kept aside until the analyses had been
developed in the first group of 19. The banner and the first panel show the first group.

## Quick start

Python 3.11 or later is needed.

```bash
git clone https://github.com/zxKyouma/Remnant.git
cd Remnant
pip install -r requirements.txt && pip install -e .

python -m remnant.download main       # Chen et al. (2021), 0.2 GB
python -m remnant.download second     # Chen S. et al. (2024), 0.5 GB
python -m remnant.download atlas      # surface of the mouse brain, 7 MB

python run_all.py                     # all analyses and figures, about 20 minutes
pytest                                # compares the results with the paper
```

Results are written to `results/` and figures to `results/figures/`. To run one part only:

```bash
python run_all.py main                      # main dataset
python analyses/returned_state.py second    # one analysis in one group of mice
python figures/figure2.py                   # one figure, from the saved results
```

<details>
<summary><b>Settings</b></summary>

| Variable | Meaning | Default |
|---|---|---|
| `REMNANT_DATA` | folder of the recordings | `data/` |
| `REMNANT_RESULTS` | folder of the results | `results/` |
| `REMNANT_WORKERS` | number of processes | 4 |

The download reads only the spike times and trial tables it needs, and continues where it stopped if
it is started again. The brain images in Figure 1A need two more files from the Allen Institute,
listed in [figures/assets/CREDITS.md](figures/assets/CREDITS.md). Without them the figure is drawn
without the images.

</details>

## Data

| Recordings | Mice | Source | License |
|---|---|---|---|
| Both ALMs, with silencing of one or both | 39 | Chen et al. (2021), [DANDI 000894](https://dandiarchive.org/dandiset/000894) (draft version) and [Zenodo 6713616](https://doi.org/10.5281/zenodo.6713616) | CC BY 4.0 on Zenodo, none stated on DANDI |
| ALM and other areas, with silencing of both ALMs | 28 | Chen S. et al. (2024), [DANDI 000363](https://doi.org/10.48324/dandi.000363/0.230822.0128) | CC0 1.0 |
| Mouse brain atlas | | [Allen CCFv3](https://atlas.brain-map.org/) | Allen Institute terms of use |

The recordings are not copied here. The folder `metadata/` holds

- `groups.csv` and `groups_second_dataset.csv`: the group of each mouse. The first group was used to
  develop the analyses and the second to test them.
- `author_labels.csv`: hemisphere, cell type and quality of each neuron of the first group, from the
  Zenodo version of Chen et al. (2021), CC BY 4.0.
- `paper_values/`: the numbers in the paper and the result each one comes from.

## From paper to code

| Figure | Shows | Scripts in `analyses/` |
|---|---|---|
| [1](figures/figure1.py) | The memory signal in ALM partially returns after bilateral silencing | `performance`, `neuron_preference`, `signal_over_time`, `separation_over_time`, `decoding_over_time` |
| [2](figures/figure2.py) | The returning signal is largely shared between hemispheres | `single_trial_distribution`, `trials_over_time`, `returned_state`, `shared_fraction_control`, `hemisphere_agreement` |
| [3](figures/figure3.py) | The returned signal is weaker than normal and varies between trials | `returned_state`, `graded_or_full`, `state_model_fits`, `strength_over_time`, `same_age_control` |
| [4](figures/figure4.py) | The returned signal predicts performance across mice | `correct_by_signal`, `performance_link` |
| [5](figures/figure5.py) | The previous choice gains influence after bilateral silencing | `previous_choice`, `second_dataset_choices`, `signal_shift` |
| [S1](figures/figure_s1.py) | Single neurons after silencing, and simulated mice with a side lean | `neuron_preference`, `side_lean_simulation`, `previous_choice` |
| [S2](figures/figure_s2.py) | The midbrain keeps part of the left/right signal during bilateral silencing of ALM | `kept_signal` |

<details>
<summary><b>All analyses</b></summary>

| Script | Calculates | Mice |
|---|---|---|
| [`returned_state`](analyses/returned_state.py) | Returned signal, sharing between hemispheres, strength and pattern (Figures 1F, 2F and 3B) | both groups |
| [`single_trial_scores`](analyses/single_trial_scores.py) | Signal in each hemisphere on every control and silenced trial, used by most later analyses | both groups |
| [`performance`](analyses/performance.py) | Percent correct and numbers of trials for each kind of light (Figure 1B, Table S2) | both groups |
| [`previous_choice`](analyses/previous_choice.py) | Influence of the previous lick on the choice (Figures 5B to 5D, Table S2, Note S5) | both groups |
| [`trial_order`](analyses/trial_order.py) | Main results on trials where the order of the sides gave no clue (Note S7, Table S3) | both groups |
| [`separation_over_time`](analyses/separation_over_time.py) | Separation of single left and right trials before, during and after the light (Figure 1G) | both groups |
| [`hemisphere_agreement`](analyses/hemisphere_agreement.py) | Rank correlation between hemispheres, as recorded and with noise removed (Figure 2G) | both groups |
| [`shared_fraction_control`](analyses/shared_fraction_control.py) | Shared fraction on control and silenced trials, both calculated in the same way (Figure 2F) | both groups |
| [`strength_over_time`](analyses/strength_over_time.py) | Strength of the state at three times after the light (Figure 3G) | both groups |
| [`signal_and_lick`](analyses/signal_and_lick.py) | Relation of the signal to the side of the lick among trials with the same instruction | both groups |
| [`same_age_control`](analyses/same_age_control.py) | Strength after silencing against a control memory of the same age, and size over all neurons | both groups |
| [`performance_link`](analyses/performance_link.py) | Predicted and actual performance after silencing, across mice (Figures 4C and 4D) | both groups |
| [`correct_by_signal`](analyses/correct_by_signal.py) | Signal on correct and error trials, and percent correct by signal (Figures 4A and 4B) | both groups |
| [`unchanged_pull`](analyses/unchanged_pull.py) | Expected effect of the previous choice after silencing if its pull did not change (Note S5) | both groups |
| [`firing_during_light`](analyses/firing_during_light.py) | Firing left during bilateral silencing, and whether it explains the relation to performance | both groups |
| [`signal_shift`](analyses/signal_shift.py) | Shift of the ALM signal toward the side of the previous lick (Figure 5F, Table S2, Note S5) | both groups |
| [`slow_changes`](analyses/slow_changes.py) | Slow changes in side preference as a source of the increase (Note S3) | both groups |
| [`second_implementation`](analyses/second_implementation.py) | Correlation of predicted and actual performance in a separately written analysis (Note S2) | both groups |
| [`sample_sizes`](analyses/sample_sizes.py) | Samples of the analyses of single-trial signals (Table S4) and the signal of single mice | both groups |
| [`shuffle_tests`](analyses/shuffle_tests.py) | P values of the returned signal, sharing and relation with performance, from shuffled data | both groups |
| [`single_trial_distribution`](analyses/single_trial_distribution.py) | Signals on single trials late in the delay, and the distribution expected under each model | both groups |
| [`mixtures`](analyses/mixtures.py) | A strong state on some trials against a graded state on all, before and after the Go cue | both groups |
| [`state_model_fits`](analyses/state_model_fits.py) | Fits the three models of the state to recorded and simulated trials of each recording | both groups |
| [`graded_or_full`](analyses/graded_or_full.py) | Is the returned state graded, or full on some trials and absent or wrong on the others? | both groups |
| [`author_labels`](analyses/author_labels.py) | Main results with the hemisphere, cell type and quality labels of the authors (Note S9) | first group |
| [`firing_after_light`](analyses/firing_after_light.py) | Firing during the light and late in the delay, silenced over control trials (Results) | first group |
| [`published_selectivity`](analyses/published_selectivity.py) | Return of selectivity as measured by Chen et al. (2021) (Note S4) | first group |
| [`neuron_preference`](analyses/neuron_preference.py) | Side preference of single neurons (Figures 1C, 1D and S1A) | first group |
| [`decoding_over_time`](analyses/decoding_over_time.py) | Decoder trained at one time and tested at another (Figure 1H) | first group |
| [`signal_over_time`](analyses/signal_over_time.py) | Left/right signal over time: averages (Figure 1F) and single trials (Figures 1E, 2C and 2D) | first group |
| [`trials_over_time`](analyses/trials_over_time.py) | All single trials over time: ordered by the left ALM (Figure 2D) and as densities (Figure 3H) | first group |
| [`population_path`](analyses/population_path.py) | Average path of the population through the trial (graphical abstract) | first group |
| [`fewer_control_trials`](analyses/fewer_control_trials.py) | Strength of the state when the axis is learned from fewer control trials | first group |
| [`side_lean_simulation`](analyses/side_lean_simulation.py) | Simulated mice that lean to one side without any influence of the previous choice (Figure S1B) | first group |
| [`drifting_preference`](analyses/drifting_preference.py) | Does one model of the previous lick and a drifting preference avoid false increases? (Note S3) | first group |
| [`kept_signal`](analyses/kept_signal.py) | Left/right signal kept by each area while ALM is silenced (Figure S2, Note S8) | second dataset |
| [`second_dataset_choices`](analyses/second_dataset_choices.py) | Influence of the previous choice in the second dataset (Figure 5E) | second dataset |

</details>

## Checks

`pytest` runs two kinds of test.

- **Simulated recordings.** Each measure has to recover a value that was built into made-up data. These
  tests need no download.
- **Numbers in the paper.** 289 values are compared with the results after
  rounding. Tests of results that have not been computed yet are skipped.

## Layout

```
remnant/      loading, inclusion rules, measures and models
analyses/     one script for each analysis
figures/      one script for each figure
metadata/     groups of mice, labels of neurons, numbers in the paper
tests/        simulated recordings and numbers in the paper
run_all.py    everything, in order
```

**Conventions.** Times are in seconds from the start of the wait in the main dataset, and from the Go
cue in the second. Light is 0 on control trials and 1, 2 or 3 when the left, right or both ALMs are
silenced. A signal of 1 is the average of correct control trials. Intervals are 95%, from drawing mice
and then the recordings of each mouse again, with replacement.

## Citation

If you use this code, please cite the paper and the authors who shared the recordings.

```bibtex
@unpublished{low2026memory,
  author = {Low, Zhen Xuen Brandon},
  title  = {Short-term memory survives bilateral frontal silencing in a weakened form},
  year   = {2026},
  note   = {Manuscript. Code: https://github.com/zxKyouma/Remnant}
}
```

- Chen, G., Kang, B., Lindsey, J., Druckmann, S. and Li, N. (2021). Modularity and robustness of
  frontal cortical networks. *Cell* 184, 3717-3730. [doi](https://doi.org/10.1016/j.cell.2021.05.026)
- Chen, S., Liu, Y., Wang, Z. A. et al. (2024). Brain-wide neural activity underlying memory-guided
  movement. *Cell* 187, 676-691. [doi](https://doi.org/10.1016/j.cell.2023.12.035)

Please also cite the datasets themselves, listed under [Data](#data).

## License

Code: [MIT](LICENSE). Drawings and brain images: see
[figures/assets/CREDITS.md](figures/assets/CREDITS.md). Questions and problems are welcome as
[issues](https://github.com/zxKyouma/Remnant/issues).
