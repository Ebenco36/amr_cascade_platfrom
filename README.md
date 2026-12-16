# AMR Cascade Platform

Software for detecting and validating directional observation patterns in routine
antimicrobial susceptibility testing (AST) data: whether the result for one antibiotic is
recorded more or less often when another antibiotic's result is resistant rather than
susceptible.

Routine AST records are incomplete. A result can be missing because the antibiotic cannot be
interpreted for the organism, was not on the laboratory's panel, or was tested or reported
selectively, as in cascade reporting. Recorded results can therefore be a selected subset of the
culture episodes in which a result could have been recorded. The platform:

1. defines, for every culture episode and antibiotic, whether a result could have been recorded
   (the eligible denominator);
2. compares, for each ordered antibiotic pair, how often the downstream result was recorded when
   the upstream result was resistant rather than susceptible;
3. validates each candidate pattern by permutation testing with false-discovery-rate control and
   bootstrap sign stability, and separately assesses replication across sites or over time;
4. follows up the validated patterns with covariate-adjusted models, sensitivity analyses,
   independent per-site analyses, a year-by-year course, a prediction benchmark and an extension
   to ESKAPE pathogens.

**Interpretation.** A directional pattern shows that the recording of one result differs with
another result. It does not establish the order of testing, a laboratory reporting rule, or
whether a missing result was never tested or was tested but not reported. The platform describes
the observation process; it does not correct resistance prevalence estimates.

## Associated study

*Directional observation patterns in routine* Escherichia coli *susceptibility testing across
three healthcare institutions.* Citation details will be added on publication.

The study analyses three publicly archived, de-identified datasets from Stanford Health Care,
ECU Health and UT Southwestern. The `directional-observation` profile reproduces its analyses.

| Quantity | Value |
|---|---|
| Adult *E. coli* culture episodes | 156,794 |
| Eligible episode–antibiotic opportunities | 4,850,020 |
| Opportunities with a recorded result | 51.1% |
| Candidate ordered antibiotic pairs | 1,040 |
| Validated patterns (escalation / suppression direction) | 435 (217 / 218) |

A complete primary run should reproduce these numbers.

## Method in brief

**Eligibility.** An episode–antibiotic opportunity is eligible when the antibiotic is
interpretable for the organism and operationally available. Interpretability excludes intrinsic
resistance, using `data/reference/intrinsic_resistance.csv` (the AMR for R `intrinsic_resistant`
data set, which follows EUCAST Expected Resistant Phenotypes v1.2) and
`data/reference/supplemental_intrinsic_resistance.csv`. An antibiotic is operationally available
when it has a recorded result for that organism at that site in at least one episode in the same
five-year period. An eligible opportunity is *observed* when a resistant, susceptible or
intermediate result is recorded.

**Escalation ratio.** For an upstream antibiotic *j* and a downstream antibiotic *k*, among
episodes in which *j* is resistant (R) or susceptible (S) and *k* is eligible:

$$
\mathrm{ER}_{j\to k}=\frac{(n_{R,\mathrm{obs}}+0.5)\,/\,(n_R+1)}{(n_{S,\mathrm{obs}}+0.5)\,/\,(n_S+1)}
$$

where $n_R$ and $n_S$ are the numbers of resistant- and susceptible-upstream episodes and
$n_{R,\mathrm{obs}}$ and $n_{S,\mathrm{obs}}$ those in which the result for *k* was recorded.
ER > 1 (escalation direction) means *k* was recorded more often when *j* was resistant; ER < 1
(suppression direction) means less often. The 0.5 continuity correction keeps ERs finite in
sparse groups.

**Candidates.** A pair is retained when it has at least 25 rows, at least 5 in each upstream
group and at least 5 with a recorded downstream result. Pairs whose results are almost always
recorded together are removed. The panel-bundling index is the smaller of two probabilities: that
*k*'s result is recorded when *j*'s is (among episodes in which *k* is eligible), and the reverse.
A pair is removed when this index is at least 0.95 and both directions have at least 25 rows.

**Validation labels.**

| Label | Criteria |
|---|---|
| `robust` | Permutation, bootstrap and replication support |
| `supported` | Permutation and bootstrap support, without replication support |
| `mixed` | At least one of the three, but neither `robust` nor `supported` |
| `insufficient` | None of the three |

- *Permutation support*: Benjamini–Hochberg q ≤ 0.05 from 1,000 within-site permutations of the
  upstream labels.
- *Bootstrap support*: in at least 80% of 1,000 episode bootstrap replicates, the ER is on the
  same side of 1 as the observed ER.
- *Replication support*: consistency across at least two sites (random-effects pooling,
  I² ≤ 50%, |z| ≥ 1.96, same direction), or the same direction in the first and last thirds of
  the data in time.

`robust` and `supported` patterns together are called **validated**. The full definitions are
in the paper's Methods.

## Workflow

![Workflow of the AMR Cascade Platform, from study data through eligibility and pattern analysis to outputs](assets/figure_for_readme.png)

*The 120 strong patterns are the validated patterns with an ER at least 1.5-fold from 1 in
either direction. The source figure is `assets/figure_for_readme.pdf`.*

## Reproducibility scope

This repository contains the code and workflows that reproduce the study's analyses from the
source CSVs:
- eligibility construction;
- pattern detection and validation;
- the adjusted models and every sensitivity and follow-up analysis;
- the prediction benchmark and the ESKAPE extension;
- the tables, the figures and the export archive.

The manuscript files and the manuscript tooling are not included. That tooling covers the
supplementary-table assembly with the quoted numbers, the supplementary prediction figures,
paper-facing audits and packaging. The runners skip those stages when their scripts are absent,
so a fresh clone runs every analysis stage.

## Installation

Tested with Python 3.12 on macOS and on a Linux SLURM cluster.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
.venv/bin/amr-cascade --help
```

The HPC submission scripts create or check `.venv` and install `requirements-hpc.txt`; add
`--skip-install` for an environment that is already prepared. The base Python installation must
be reachable from every compute node, because a virtual environment is not a portable runtime.
Requirements set minimum versions only. The exact versions used for a run are recorded at export
(see [Run records](#run-records)).

## Data

Download the three source archives:

| Site identifier | Institution | Source |
|---|---|---|
| `armd` | Stanford Health Care | [doi:10.5061/dryad.jq2bvq8kp](https://doi.org/10.5061/dryad.jq2bvq8kp) |
| `armd_ecuh` | ECU Health | [doi:10.5061/dryad.7sqv9s55x](https://doi.org/10.5061/dryad.7sqv9s55x) |
| `armd_utsw` | UT Southwestern | [doi:10.5061/dryad.0rxwdbsd5](https://doi.org/10.5061/dryad.0rxwdbsd5) |

Extract each archive into its own folder, keeping the original file names:

```text
data/raw/
├── armd/        microbiology_cultures_cohort.csv, ..._microbial_resistance.csv, ...
├── armd_ecuh/   00_microbiology_cultures_cohort.csv, 07_..._microbial_resistance.csv, ...
└── armd_utsw/   microbiology_cultures_cohort.csv, ..._microbial_resistance.csv, ...
```

`data/reference/canonical_table_map.yaml` lists the exact file expected for each table at each
site. The ECU Health files carry numeric prefixes. Column schemas and mappings are in
`configs/base/schema.yaml` and the other base configuration files. The source datasets are not
part of this repository and keep their own terms of use.

The reference tables used by the analysis are in the repository:

| File | Purpose |
|---|---|
| `data/reference/intrinsic_resistance.csv` | Intrinsic resistance (AMR for R, EUCAST Expected Resistant Phenotypes v1.2) |
| `data/reference/supplemental_intrinsic_resistance.csv` | Additional non-interpretable organism–antibiotic combinations, each with a reason |
| `data/antibiotic_classification_complete.csv` | Antibiotic classes, WHO AWaRe categories and display labels |
| `data/AWaRe Classification 2025.csv` | WHO AWaRe 2025 list, used by a test that checks the categories above |

Two of these files keep the licence of their source, not the MIT licence:
- `intrinsic_resistance.csv` comes from the AMR for R package (GPL-2.0,
  <https://amr-for-r.org/reference/intrinsic_resistant.html>).
- `AWaRe Classification 2025.csv` and `AWaRe Classification 2023.csv` are sheets of the WHO
  AWaRe classification (CC BY-NC-SA 3.0 IGO). The 2025 sheet is from WHO publication B09489
  (<https://www.who.int/publications/i/item/B09489>).

## Running the analysis

### Full study on a SLURM cluster

Inspect the dry run before submitting:

```bash
CASCADE_PARTITION=long \
bash scripts/submit_everything_hpc.sh \
  --partition main \
  --cascade-partition long \
  --sites armd,armd_ecuh,armd_utsw \
  --organisms "ESCHERICHIA COLI" \
  --publication directional-observation \
  --hide-figure-titles \
  --dry-run
```

Remove `--dry-run` to submit. Partition names depend on the cluster; check the printed resource
requests and job dependencies first. The submission queues:
- the primary run;
- the three availability-sensitivity runs;
- the follow-up analyses: site-by-period permutation, patient-cluster bootstrap, ridge-penalty
  refit and the year-by-year course.

Add `--skip-ingestion --skip-preprocessing --skip-harmonization --skip-comorbidity --skip-gold`
only when those input layers already exist and are compatible.

The ESKAPE extension runs after the primary run:

```bash
bash scripts/submit_pipeline_dag_hpc.sh --run-eskape \
  --skip-ingestion --skip-preprocessing --skip-harmonization --skip-comorbidity --skip-gold \
  --skip-cascade --skip-prevalence --skip-reporting --skip-dataset-summary --skip-install --dry-run
```

Do not use `submit_everything_hpc.sh --with-eskape` for this. It requires `--publication all`,
which moves the finished gold and cascade outputs aside and rebuilds them.

### Without SLURM

`scripts/run_pipeline_gcp_dag.sh` runs the core pipeline on a single machine.

### Small test runs

Both options below need the downloaded source data; no stand-alone demonstration dataset is
included. Small runs check that the code executes, not the strength of the findings: the `mac`
environment uses 50 permutation and bootstrap replicates, against 1,000 on HPC.

**Sample of the source data:**

```bash
bash scripts/run_pipeline_mac_dag.sh \
  --env mac \
  --sample-fraction 0.001 \
  --sites armd,armd_ecuh,armd_utsw \
  --organisms "ESCHERICHIA COLI" \
  --skip-prevalence \
  --dry-run
```

The `mac` environment writes to the same `data/` root as production. Use a separate checkout to
keep a production run intact. Sampling still reads the full source files.

**Synthetic replica:** builds synthetic CSVs from an aggregate profile of the source data (no
record-level data are kept), then runs the whole cluster workflow locally in dependency order:

```bash
.venv/bin/python scripts/create_raw_replica_dataset.py all --scale 0.03
bash scripts/run_replica_end_to_end.sh --dry-run
```

Remove `--dry-run` after checking the planned steps. The replica tests the software only; its
results say nothing about the study's findings.

### Tests

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests/unit tests/contract -q
```

Run each script with `--help` to see all of its options.

## Configuration

Settings are read from `configs/base/*.yaml` and overridden by
`configs/environments/<environment>.yaml`.

| File | Contents |
|---|---|
| `configs/base/cascade.yaml` | Screening thresholds, continuity correction, validation criteria, random seed |
| `configs/environments/hpc.yaml` | Production settings, including 1,000 permutation and bootstrap replicates |
| `configs/base/features.yaml` | Clinical and pattern-derived features |
| `configs/base/modeling.yaml` | Prediction models and threshold selection |
| `configs/base/reporting.yaml` | Tables and figures |

## Recovery and reuse

Completed stages are reused when their readiness checks pass. Runs with a publication profile
also check validation provenance. Reuse does not guarantee that outputs are still scientifically
compatible after inputs or methods change.

To recover from a failed job:
1. Read the job's `.err` and `.out` files in `logs/`. Confirm its state with SLURM accounting
   (`TIMEOUT`, `OUT_OF_MEMORY` or a cancelled dependency).
2. Dry-run a targeted resubmission and check which jobs it would submit.
3. Resubmit only the failed analysis and the outputs that depend on it.

`--force-rerun-existing` disables reuse for every enabled stage, and `--fresh` rebuilds the input
and analysis layers. Neither is a resume option. Do not edit provenance records to bypass
compatibility checks. Leave `src/`, `scripts/` and `configs/` unchanged while jobs are queued or
running. An unfinished ESKAPE target restarts its analysis; individual permutation iterations
are not resumed.

## Outputs and export

With the production settings:

| Location | Contents |
|---|---|
| `data/gold/` | Episodes, observation, eligibility and ordered pair rows |
| `data/artifacts/cascade/` | Escalation ratios, validation labels and adjusted results |
| `data/artifacts/eskape_validation/` | ESKAPE results by scope, target and organism |
| `data/features/`, `data/artifacts/modeling/` | Prediction inputs and models |
| `outputs/tables/`, `outputs/figures/` | Tables and figures |
| `outputs/reports/`, `logs/` | Manifests, diagnostics and execution records |

*E. coli* outputs are under `combined/organisms/escherichia_coli/` within these folders.
Reporting regenerates tables and figures from saved results but cannot replace missing upstream
results, so keep both `data/` and `outputs/`.

After all jobs have finished, preview the export:

```bash
bash scripts/archive_export_artifacts.sh --publication directional-observation --dry-run
```

Remove `--dry-run` to write the archive, its manifest and checksum to `export_archives/`.
Archiving does not modify or delete the run. The script refuses to export an unfinished or stale
run (`--allow-incomplete` overrides this). It checks that:
- no jobs are queued or running;
- the validation results and the cohort characteristics table exist and come from the current
  code;
- the paper-facing audit passed, where that tool is present;
- after a covariate re-run (`scripts/submit_covariate_fix_hpc.sh`), its key outputs and the
  profile's figures are newer than its submission.

By default it also requires all 24 ESKAPE targets (six pathogen groups, three sites and the
combined analysis) to be finished, because the study reports the ESKAPE extension. Pass
`--eskape-expected 0` to export an *E. coli*-only run.

The archive contains `data/artifacts`, `data/gold`, `data/features`, `data/metadata`,
`data/reference`, `outputs`, `logs` and the availability-sensitivity runs. Use `--include-path`
to add more.

## Run records

Provenance is recorded when each stage runs, not only at export. Every finished cascade and
ESKAPE result folder contains a `_SUCCESS.json` that records:
- the git commit, whether the code had uncommitted changes, and a hash of those changes;
- a SHA-256 hash of the configuration;
- the size and row count of each input file;
- the Python and key package versions, the platform and the host.

| Item | Where |
|---|---|
| Per-stage provenance | `_SUCCESS.json` in each cascade and ESKAPE result folder |
| Full package list at submission | `logs/environment_lock_<date>_<time>.txt` |
| Code and packages at export | `logs/export_record.txt`, `logs/export_pip_freeze.txt` |
| Random seed | `configs/base/cascade.yaml` (`random_seed`) |
| Replicate counts | `configs/environments/<environment>.yaml` |
| Archive integrity | Manifest and SHA-256 checksum written next to the archive |
| Source data | The Dryad DOIs above |

## Repository layout

- `src/amr_cascade_platform/`: analysis, modelling, reporting and visualisation code
- `scripts/`: stage runners, orchestration, audits and export
- `configs/`: schemas, defaults and environment overrides
- `data/reference/`: reference tables used by the analysis
- `tests/`: unit and contract tests

## Citation

If you use this software, please cite the associated study. The citation, an archived software
release and a `CITATION.cff` file will be added on publication. To reproduce the published
results, use that release rather than the latest commit.

## License

The code is released under the MIT License (see `LICENSE`). The reference files listed under
[Data](#data) keep their own licences. The source datasets are not part of this repository and
keep their own terms.
