# MEG-Based Speech Detection for Human–Machine Interfaces: How Well Do Sensor Attributions Explain Within-Segment Changes in Decoder Scores?

This repository contains the [analysis notebook](experiement.ipynb) for a study of MEG speech detection during audiobook listening. The analysis distinguishes two questions. Do independently trained models highlight similar sensor locations? Within a single speech segment, how closely do the signed effects at those locations follow the change in the complete decoder’s score?

## Start here

The notebook preserves the experimental history. The first cells recover a previous run. **Choose the relevant section before running any code.** Running the whole notebook consecutively can start training jobs and mix exploratory results with the main analyses.

This guide refers to [the archived notebook](https://github.com/lifei1111122222-alt/Brain/blob/a30f87d233eff8ca002c432902be5abd1abfff84/experiement.ipynb). Cell numbers are zero-based indices in the notebook JSON, counting Markdown as well as code. They differ from Jupyter execution counts. Keep the filename `experiement.ipynb` and cell order, since several functions read model definitions from specific cells.

To locate definitions without executing the notebook, run this in the folder containing the file.

```python
import json
from pathlib import Path

nb = json.loads(Path("experiement.ipynb").read_text(encoding="utf-8"))
for index in [6, 152, *range(156, 165)]:
    source = "".join(nb["cells"][index]["source"])
    print(index, source.splitlines()[0])
```

## Environment and inputs

The study used Python 3.10.19, PyTorch 2.10.0 with CUDA 12.8, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, pandas 2.3.3, h5py 3.16.0, Braindecode 1.2.0 and Matplotlib 3.10.8. The working environment also included JupyterLab 4.5.6, MNE 1.10.2 and einops 0.8.2. The full training workflow was developed for a CUDA GPU. Some recovery and analysis routines run on CPU.

Obtain the recordings from [LibriBrain](https://huggingface.co/datasets/pnpl/LibriBrain) and [LibriBrain2](https://huggingface.co/datasets/pnpl/LibriBrain2) under their respective data terms. Preserve the file names. Make the original and additional Sherlock1 runs visible together under the same data root. Each Sherlock identifier refers to an audiobook in the same listening paradigm.

```text
working-directory/
    experiement.ipynb
    outputs/tables/
    outputs/figures/

data-root/
    Sherlock1/derivatives/serialised/*.h5
    Sherlock1/derivatives/events/*_events.tsv
    ...
    Sherlock9/derivatives/serialised/*.h5
    Sherlock9/derivatives/events/*_events.tsv
```

For the source motion controls, retain the corresponding head-position files and preprocessed FIF timing metadata. There are no participant recordings or trained checkpoint files in this repository.

Use a working copy. Set the kernel's working directory to the notebook folder and create the two output directories above. Replace the Windows working-directory and data-root literals in the relevant cells, including the paths used by functions that read other cells. The original variables include `WORK_DIR`, `WORK`, `PB_WORK`, `DATA_ROOT`, `DATA`, `AT_DATA`, `NROOT` and `REPORT_TABLE`. Check paths inside function definitions as well as cell headers. Retain the relative directory layout.

## Choose a starting point

### Recover a saved run

Cells 2, 4, 6, 8 and 10 inspect the environment, load the original `experiment_checkpoint.pt`, rebuild the model definitions, restore weights and summarize saved predictions. They require the populated historical checkpoint, including earlier model states. An empty file or a newly trained model alone cannot restore that history. The published comparator workflow uses a separate `published_baseline_checkpoint.pt`. Only load checkpoints you trust.

### Train the primary models from random initialization

1. Start in a fresh working directory with the notebook and data layout above. Skip the opening recovery cells. Cell 156 reads the classes in cells 6 and 152 and the label function in cell 152 directly from the notebook.
2. Place the training statistics file `expanded_external_train_fixed_stats.csv` from the supplementary source package in `outputs/tables/`. It has 612 rows with columns `FeatureIndex,FeatureMean,FeatureStd,RawMean,RawStd`. Raw statistics occupy rows 0–305. Feature order is 306 log-RMS values followed by 306 log-theta values. The original file has SHA-256 `dc02d32ed9551e4a675a92b15c17336184006e361e1b0bab0e0aab99f2269c53`.
3. If reconstructing the statistics from the public data, pool waveform moments across the first 256 non-overlapping 200-sample windows per source training recording. Pool feature moments across all valid source training windows. Use the transformations in `ut_features` before its standardization step. Exclude validation, test and all additional recordings. Cell 159 contains `audit_unified_normalization_provenance`.
4. Cell 156 reads a dictionary for persistence even on a fresh run. In a new analysis directory, use the setup below before loading cell 156. Exclusive creation prevents overwriting an existing checkpoint. Execute the setup in the kernel without inserting cells into the archived notebook.

```python
from pathlib import Path
import torch

work = Path.cwd()
assert (work / "experiement.ipynb").is_file()
assert (work / "outputs/tables/expanded_external_train_fixed_stats.csv").is_file()
with (work / "experiment_checkpoint.pt").open("xb") as f:
    torch.save({}, f)
UNIFIED_RUN = False
```

5. With the paths configured and `UNIFIED_RUN` set to `False`, cell 156 loads the definitions and constructs the recording manifest. Check for 89 training recordings, one validation recording and one internal test recording. Calling `run_unified_experiments()` starts training and builds a temporary HDF5 cache. Keep the cache for downstream routines that read it. Full training requires substantial time and disk space.
6. Cells 161–164 contain the published architectures and their training workflow. Cell 163 defines `run_published_baseline_experiments` and `pb_merge_published_checkpoint`. The published baseline jobs write a separate checkpoint by default. Merge only complete runs when the main writer is idle. The earlier architecture adaptations in cell 156 are distinct from the final published comparators.

The training initialization above is specific to the unified workflow. Later cells also contain earlier exploratory blocks that assume legacy model states. Use the named definitions below with their imports, configuration and dependencies. The notebook is an analysis record, and the historical checkpoint recovery path requires files outside this repository.

## Map the paper to the code

| Question | Cell indices and entry points | Files under `outputs/tables/` |
|---|---|---|
| How reproducible are the maps? | 158, `run_unified_attribution_validation` | `unified_attribution_validation_sample_manifest.csv`, `unified_attribution_validation_stability.csv` |
| How do signed attributions compare in new listeners? | 158, `run_external_attribution_fidelity` | `external_attribution_fidelity_subjects.csv`, `external_attribution_fidelity_paired_subject_statistics.csv` |
| How do single and sequential replacements differ? | 158, `at_curves` and the unified comparison | `unified_attribution_validation_summary.csv`, `unified_attribution_validation_curves.csv` |
| What changes under the fidelity penalty? | 158, `run_matched_lambda_validation` followed by the listener analysis | `matched_local_fidelity_performance.csv`, `matched_local_fidelity_attribution.csv` |
| How do the models and component ablations compare? | 156, 161–164, 159–160, `build_published_paired_reports` and `write_published_manuscript_tables` | `published_main_results.csv`, `published_paired_statistics.csv`, `unified_architecture_ablation.csv` |
| Does a frozen decoder transfer? | 157, `evaluate_published_full_record_external` | `published_external_full_record_summary.csv`, `published_external_full_record_window_manifest.csv` |
| How does the onset response compare with the GAM map? | 159, independent speech-onset analysis | `independent_evoked_protocol.csv`, `independent_evoked_spatial_summary.csv` |

The table names refer to pipeline outputs. The repository contains the generating code. The supplementary protocol table gives the sampling and inference units.

## Protocol checks

- Listener 0, books 1–7, supplied the source recordings. Reserve Sherlock1 sessions 11 and 12 for validation and internal testing. There are 236,740 training, 1,671 validation and 1,772 test windows.
- Primary comparisons use seeds 42, 123 and 7. The five-fit analysis also uses 11 and 17. The four-recording comparison samples eight windows per recording and holds the context from the evaluated recording fixed.
- The frozen comparison uses the source context from listener 0, Sherlock1 session 1. It covers 24 recordings from 12 additional listeners hearing the same two chapters and 23 recordings from the source listener hearing books 8 and 9.
- The listener-level attribution analysis uses 32 windows per recording in the 24 new-listener recordings. Each replacement takes the three waveforms and six derived features at the same location from source training window 686. The 768 windows are summarized within 12 listeners.
- The supplementary two-seed analysis uses a different normalization and ablation scheme. Keep those summaries separate from the matched, fixed-context results.
