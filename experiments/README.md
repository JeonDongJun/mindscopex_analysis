# Colab experiment runner

This directory is the batch-experiment layer next to the exploratory notebooks.
The notebooks remain useful for inspection and explanation; files here run the
same core `mindscopex_analysis` functions as reproducible Colab jobs.
Repository-wide module boundaries are documented in
[../docs/architecture.md](../docs/architecture.md).

## Layout

- `configs/`: one TOML file per experiment setting.
- `suites/`: ordered groups of config files.
- `jobs/`: Python entry points that run actual experiments.
  - `crt_text_responses.py`: behavioral CRT baseline (notebook 00).
  - `jacobian_lens_crt.py`: held-out Hagendorff CRT Jacobian-lens fit/readout with a
    plain logit-lens control.
  - `research_experiments.py`: the **controlled study** — train/test split, random-
    direction null, matched-control specificity, and a free-generation accuracy
    readout. See [../docs/study_design.md](../docs/study_design.md).
- `runners/`: local Colab launcher, remote bootstrap renderer, and artifact helpers.
- `run_colab.sh`: WSL-friendly wrapper around the launcher.

## Controlled study

The study discovers the lure feature on a train split and validates it on held-out
items — as teacher-forced margin *and* as free-generation accuracy. Which notebooks
motivated it is reviewed in [../docs/notebook_paper_audit.md](../docs/notebook_paper_audit.md).

```bash
# whole study (long; raise the timeout)
./experiments/run_colab.sh experiments/suites/study.toml -s mindscopex --gpu A100 --exec-timeout 9000

# all model sizes; switches from A100 to H100 before 27B
./experiments/run_colab.sh experiments/suites/study_all.toml -s mindscopex-all --exec-timeout 18000

# one stage at a time
./experiments/run_colab.sh experiments/configs/study_discover_2b.toml -s mindscopex
./experiments/run_colab.sh experiments/configs/study_behavioral_2b.toml -s mindscopex
```

For mixed-accelerator suites such as `study_all.toml`, do not pass `--gpu`: a
command-line override applies to every config. The launcher verifies the current
session hardware and replaces the runtime when the next config requires a
different accelerator. Transient allocation failures are retried; tune this with
`--allocation-attempts` and `--allocation-retry-delay`.

Design, datasets, and interpretation: [../docs/study_design.md](../docs/study_design.md).

## First smoke run

From WSL:

```bash
cd ~/dev/colab
./experiments/run_colab.sh experiments/suites/smoke.toml --session mindscopex-smoke
```

The launcher creates a local run directory under `results/runs/`, uploads the
current workspace as an archive to Colab, runs the configured job, downloads a
zip of the remote artifacts, exports the Colab execution log, and stops the VM
unless `--keep` is passed.

Use `--dry-run` to verify packaging without contacting Colab:

```bash
./experiments/run_colab.sh experiments/suites/smoke.toml --dry-run
```

## Source modes

The default config uses:

```toml
[remote]
source = "archive"
```

This uploads the current local workspace, including uncommitted experiment
changes, while excluding `.git`, `.venv`, `outputs/`, `results/`, and cache
directories. For fully pushed, reproducible runs you can switch to:

```toml
[remote]
source = "git"
repo_url = "https://github.com/JeonDongJun/mindscopex_analysis"
repo_ref = "main"
```

## Artifacts

Each CRT text-response run writes:

- `responses.json`: full generated responses and metadata.
- `summary.md`: readable report.
- `summary.json` and `family_summary.json`: aggregate tables.
- `figures/*.png`: quick review plots.
- `manifest.json`: config, environment, GPU, seed, and git metadata.

Each `research_experiments` run writes:

- `<figure>.csv`: paper-ready CSV per kind (`phenomenon.csv`, `discover_localization.csv`,
  `causal_heldout.csv`, `behavioral.csv`, `control_specificity.csv`) with a matching
  `<figure>.png` preview. Copy the ones you want into `paper/data/`.
- `study_feature.json`: the discovered (or pinned) lure feature (layer, id).
- per-kind `summary.json` / raw rows, and `manifest.json` (config, kinds, split,
  environment, GPU, git).

The local launcher also writes `launcher_manifest.json`, `colab_log.md`, and
`colab_log.jsonl` in the corresponding `results/runs/<timestamp>_<run>/` folder.

## Free-answer SAE feature falsification

The 2026-10-04 development follow-up tests individual official 27B SAE features,
not whole-state answer transfer. See
[the research design](../docs/feature_discovery_design_2026_10_04.md).
The three independent configs are `sae_freegen_L47_27b_20261004.toml`,
`sae_freegen_L55_27b_20261004.toml`, and `sae_freegen_L63_27b_20261004.toml`.
Run each with a distinct Colab session through `launch_colab.py`.

Each run saves frozen candidate IDs, actual TopK activations, identity controls,
half/full removal, source-amplitude addition, three norm-matched random controls,
and the complete free answers. The discovery cohort has only two semantic pairs;
generation seeds must not be counted as additional independent questions.
`scripts/analyze_sae_freegen_falsification.py` recomputes whole-number labels from
raw outputs before producing cross-layer JSON and CSV comparisons. It does not
overwrite the archived experiment output.

## Broader causal screen and SAE state decomposition

The follow-up uses three stages, with distinct Colab session names per layer:

1. `sae_causal_screen_L{31,47,55}_27b_20261004.toml`: test every positive active
   TopK feature at the last input position and a prespecified semantic anchor.
   Freeze candidates using discovery seeds only, then automatically run new-seed,
   variant, arithmetic, and random-direction checks without reloading the model.
2. `sae_state_decomposition_L{47,55,63}_27b_20261004.toml`: split the clean-minus-trap
   state difference into SAE reconstruction and reconstruction-error components.
   This is answer-aware coverage diagnosis, not isolated trap-feature suppression.
3. `sae_contrast_partition_L{47,55,63}_27b_20261004.toml`: run the same job with
   `partition_only = true`, testing activation-decreasing and activation-increasing
   components separately on new generation seeds. Transfer uses fixed source
   vectors, not each recipient's actual feature amplitudes.

All jobs use strict full-output numeric scoring and abort on identity-control
failure. Raw responses, baseline seeds, source vectors, configuration snapshots,
and timing are retained. The semantic hook edits one anchor token during prefill,
not the entire phrase or decode steps. Variants remain development diagnostics;
seed repeats do not constitute independent semantic items.

Use `scripts/analyze_sae_causal_screen.py` for stage 1 and
`scripts/analyze_sae_state_decomposition.py` for stages 2 and 3, passing completed
local run directories followed by `--output-dir <analysis-directory>`. The latter
supports both component schemas. See the
[research record](../docs/feature_discovery_design_2026_10_04.md) for results,
limitations, and the next decision.

## Hagendorff Jacobian-lens comparison

The comparable pilots use a shared seed and disjoint 15-case fit / 30-case
evaluation split for Qwen3.5 2B, 9B, 27B, and 35B-A3B. After the GPU runs are
downloaded, build the self-contained web report with:

```bash
PYTHONPATH=src:. python scripts/build_j_lens_web_report.py
```

The report is written to `docs/reports/j_lens_hagendorff_2026_09_13.html` and
automatically selects the latest completed pilot for each model.
