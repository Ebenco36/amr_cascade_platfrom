#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash scripts/submit_pipeline_dag_hpc.sh [options]

Submit the AMR Cascade Platform as a SLURM dependency graph. Independent site
and organism tasks are submitted separately, dependencies are enforced with
afterok, and a failed stage does not waste every downstream stage.

Default mode is manuscript-safe:
  - per-site ingestion/preprocessing can run concurrently
  - harmonization runs after all site preprocessing succeeds
  - per-site comorbidity pre-aggregation runs only when feature build is enabled
  - combined organism gold/cascade/prevalence/report run as dependency chains
  - site-level cascade, pooled all-organism sensitivity, feature build, and
    training are skipped unless explicitly enabled

Options:
  --sites SITE1,SITE2          Default: armd,armd_ecuh,armd_utsw
  --organisms O1,O2            Default: ESCHERICHIA COLI
  --partition NAME             Default: main
  --python-bin PATH            Python 3.12 to use for the venv and all SLURM jobs.
                               Default: auto-detect (prefers system Python at
                               /usr/bin/python3.12 over conda Python, because the
                               conda stdlib may not be mounted on compute nodes).
                               Example: --python-bin /usr/bin/python3.12
                               If the venv is missing the script creates it; see
                               --skip-install for package updates.
  --skip-ingestion
  --skip-preprocessing
  --skip-harmonization
  --skip-comorbidity
  --skip-gold
  --skip-cascade
  --skip-prevalence
  --skip-reporting
  --skip-dataset-summary
  --run-site-cascade           Also run site-level organism gold/cascade jobs.
  --run-features               Build combined model-ready features.
  --run-training               Train combined downstream-testing models.
  --run-threshold-comparison   Compare validation-site holdout with patient-grouped
                               OOF threshold selection using the same
                               clinical-no-cascade logistic model.
  --threshold-strategy MODE    Threshold selection for training: validation_holdout
                               (legacy) or grouped_oof (patient-grouped training CV).
  --run-eskape                 Run ESKAPE-family cascade validation (site + combined
                                scope) as one independent job per target, rather than
                                one sequential job looping over all targets. Each
                                target gets its own memory/time budget and can run in
                                parallel with the others; a re-submission skips
                                targets whose output already exists, matching every
                                other stage here.
  --run-all-figures            Export every registered reporting figure family,
                               including opt-in dataset characterization figures.
  --publication all|directional-observation|manuscripts
                               Default all. manuscripts covers both papers only.
                               directional-observation (paper 1; internal name paper1)
                               skips prevalence and the broad
                               dataset-summary job; reports only its cited figures.
                               Its final artifact audit is queued by submit_everything_hpc.sh.
  --after-job JOBID[:JOBID]   Wait for these upstream SLURM jobs (variant input barrier).
  --hide-figure-titles         Remove global figure titles/subtitles, preserving panel labels.
  --validation-only            Stop combined analysis at validation merging (for
                               availability sensitivity runs); no final regression/report.
  --include-site-comparison-figures
                               Include site-vs-combined and cross-site concordance
                               figures during reporting using existing site-cascade
                               artifacts. This does not rerun site cascade; use
                               --run-site-cascade without --skip-cascade when those
                               artifacts need to be regenerated.
  --run-audit                  Run scientific traceability/contract audit after
                               manuscript-facing outputs are generated.
  --run-readiness-audit        Run publication-readiness audit after each organism's
                               report outputs are generated.
  --run-publication-package    Shortcut for --run-site-cascade
                               --include-site-comparison-figures --run-features
                               --run-training --run-threshold-comparison --run-eskape
                               --run-all-figures
                               --run-audit --run-readiness-audit.
  --eskape-targets T1,T2        Default: Enterococcus,Staphylococcus,Klebsiella,
                                Acinetobacter,Pseudomonas,Enterobacter
  --delete-venv                Delete the existing .venv before bootstrapping,
                               forcing a clean reinstall of all Python packages.
                               Use this when switching Python versions or when
                               packages are corrupted.
  --setup-only                 Create .venv or bring its packages up to date, then
                               exit without submitting anything.
  --skip-install               Use .venv as it is: check that it imports, never
                               install. By default every submission installs into
                               .venv whenever requirements-hpc.txt, requirements.txt
                               or pyproject.toml changed since the last install.
  --fix-stale-gold             Before submitting, move aside any existing
                               gold-layer output (data/gold/.../organisms/<slug>)
                               for every organism/scope this invocation would
                               touch, to a timestamped stale_backup_<TS>/
                               directory. Use after a code change that alters
                               gold-layer construction (eligibility, pair
                               generation) -- run_gold.py's own
                               "if output exists: return" check is otherwise
                               independent of --force-rerun-existing and will
                               silently keep the old output.
  --fix-stale-cascade           Same, for cascade-layer output
                               (data/artifacts/cascade/.../organisms/<slug>,
                               including validation_shards/). Use after a code
                               change to any cascade analyzer, the adjusted
                               model, or validation logic.
  --fix-stale                  Shorthand for --fix-stale-gold --fix-stale-cascade.
  --force-rerun-existing       Submit enabled stages even when outputs exist.
  --dry-run                    Print sbatch commands without submitting.
  --allow-dirty-checkout       Submit even though src/, scripts/ or configs/ differ from
                               the checked-out commit. By default this is refused, so
                               every result traces to one commit.
  --wait                       After submission, block until all jobs finish
                               and print a final per-job status table. Exits
                               non-zero if any job did not complete cleanly.
  --monitor-interval N         Seconds between status polls when --wait is
                               active. Default: 60.
  --status JOBFILE             Skip submission and instead report the current
                               state of jobs listed in JOBFILE (one job ID
                               per line; lines starting with # ignored).
  --help                       Show this message.

Memory/time environment overrides (defaults below include a safety margin
to avoid TIMEOUT cuts; lower them only if you are confident a stage will
finish faster on your data):
  CPUS_PER_TASK       default 8
  INGEST_MEM          default 128G       INGEST_TIME          default 12:00:00
  PREPROCESS_MEM      default 256G       PREPROCESS_TIME      default 16:00:00
  HARMONIZE_MEM       default 384G       HARMONIZE_TIME       default 20:00:00
  COMORBIDITY_MEM     default 256G       COMORBIDITY_TIME     default 16:00:00
  GOLD_MEM            default 256G       GOLD_TIME            default 16:00:00
  CASCADE_MEM         default 512G       CASCADE_TIME         default 24:00:00
  CASCADE_SHARD_NUM   default 41         (edges per shard ≈ ceil(total/41), ~40 for E. coli)
  CASCADE_SHARD_MEM   default 512G       CASCADE_SHARD_TIME   default 36:00:00
  CASCADE_MERGE_MEM   default 64G        CASCADE_MERGE_TIME   default 04:00:00
                      (shard jobs replay the pre-validation pipeline then validate ~40 edges
                      each; ~24h per shard. Merge job applies global BH-FDR across all
                      shards. Main cascade job loads the merged parquet and skips validation.)
  CASCADE_SITE_SHARD_NUM  default 22     (used only with --run-site-cascade; sized for the
                      largest observed single-site edge count, ~850-900 edges, at ~40/shard.
                      Reuses CASCADE_SHARD_MEM/TIME and CASCADE_MERGE_MEM/TIME -- per-site
                      shards are the same scale of work as combined-scope shards.)
  --cascade-partition NAME     Partition for cascade, features, training, and ESKAPE
                               jobs. Default: long (has Python 3.12 and sufficient
                               wall-time). Must have Python 3.12 — jobs use the same
                               .venv and the interpreter must exist on its nodes.
  CASCADE_PARTITION   env-var override for the above (same semantics)
  PREVALENCE_MEM      default 256G       PREVALENCE_TIME      default 16:00:00
  FEATURE_MEM         default 512G       FEATURE_TIME         default 12:00:00
  TRAINING_MEM        default 512G       TRAINING_TIME        default 12:00:00
  REPORT_MEM          default 384G       REPORT_TIME          default 08:00:00
  ESKAPE_MEM          default 512G       ESKAPE_TIME          default 48:00:00
                      (per ESKAPE target; each target job filters cohort, builds its
                      own gold layer, and runs full cascade validation -- comparable
                      weight to CASCADE_MEM/CASCADE_TIME, not a lighter stage.)

IMPORTANT — run this script directly in a tmux/screen session, NOT via sbatch.
The submission itself is fast (seconds). The individual jobs run under SLURM
with their own time limits and continue even if you disconnect.
  tmux new -s pipeline
  bash scripts/submit_pipeline_dag_hpc.sh --run-features --run-training
  # Ctrl-B D to detach; tmux attach -t pipeline to reattach
If you accidentally sbatch this script it will be killed by the partition's
wall-clock limit before all jobs finish submitting.
EOF
}

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  PROJECT_ROOT="$(cd "${SLURM_SUBMIT_DIR}" && pwd)"
else
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

SITES=(armd armd_ecuh armd_utsw)
ORGANISMS=("ESCHERICHIA COLI")
ESKAPE_TARGETS=(Enterococcus Staphylococcus Klebsiella Acinetobacter Pseudomonas Enterobacter)
PARTITION="main"
PYTHON_BIN="${PYTHON_BIN:-}"
# --env selects which configs/environments/<name>.yaml every sub-script loads
# (default hpc, the primary production config). --data-root MUST be set to
# that same config's environment.data_root whenever --env is not "hpc" --
# PathManager derives every dataset path (including gold/artifacts) from
# data_root alone with no other environment-specific segregation, so an
# --env/--data-root mismatch here would make this script's own readiness
# checks look at the wrong directory (silently re-running finished work, or
# silently reporting a stage "ready" when it never ran under that env).
ENV_NAME="hpc"
DATA_ROOT_DIR="data"
# The selected environment's reporting.tables_dir / reports_dir under the project
# root; read from its config after argument parsing (resolve_environment_layout).
TABLES_ROOT="${PROJECT_ROOT}/outputs/tables"
REPORTS_ROOT="${PROJECT_ROOT}/outputs/reports"
FIX_STALE_GOLD=0
FIX_STALE_CASCADE=0
# Never inherit VENV_SITE from the caller. A stale path would point at packages
# for a different Python version or a different venv rebuild.
VENV_SITE=""
DELETE_VENV=0
SETUP_ONLY=0
SKIP_INSTALL=0
DRY_RUN=0
ALLOW_DIRTY_CHECKOUT=0
WAIT_FOR_JOBS=0
MONITOR_INTERVAL=60
STATUS_FILE=""

RUN_INGESTION=1
RUN_PREPROCESSING=1
RUN_HARMONIZATION=1
RUN_COMORBIDITY=1
RUN_GOLD=1
RUN_CASCADE=1
RUN_PREVALENCE=1
RUN_REPORTING=1
RUN_DATASET_SUMMARY=1
RUN_SITE_CASCADE=0
RUN_FEATURES=0
RUN_TRAINING=0
RUN_THRESHOLD_COMPARISON=0
THRESHOLD_STRATEGY=""
RUN_ESKAPE=0
RUN_ALL_FIGURES=0
RUN_SITE_COMPARISON_FIGURES=0
RUN_AUDIT=0
RUN_READINESS_AUDIT=0
PUBLICATION=all
HIDE_FIGURE_TITLES=0
VALIDATION_ONLY=0
REUSE_EXISTING=1

split_csv() {
  local raw="$1"
  local -n out_ref="$2"
  IFS=',' read -r -a out_ref <<< "${raw}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sites)
      [[ $# -ge 2 ]] || { echo "--sites requires a value" >&2; exit 2; }
      split_csv "$2" SITES
      shift 2
      ;;
    --organisms)
      [[ $# -ge 2 ]] || { echo "--organisms requires a value" >&2; exit 2; }
      split_csv "$2" ORGANISMS
      shift 2
      ;;
    --partition)
      [[ $# -ge 2 ]] || { echo "--partition requires a value" >&2; exit 2; }
      PARTITION="$2"
      shift 2
      ;;
    --cascade-partition)
      [[ $# -ge 2 ]] || { echo "--cascade-partition requires a value" >&2; exit 2; }
      CASCADE_PARTITION="$2"
      shift 2
      ;;
    --python-bin)
      [[ $# -ge 2 ]] || { echo "--python-bin requires a value" >&2; exit 2; }
      PYTHON_BIN="$2"
      shift 2
      ;;
    --env)
      [[ $# -ge 2 ]] || { echo "--env requires a value" >&2; exit 2; }
      ENV_NAME="$2"
      shift 2
      ;;
    --data-root)
      [[ $# -ge 2 ]] || { echo "--data-root requires a value" >&2; exit 2; }
      DATA_ROOT_DIR="$2"
      shift 2
      ;;
    --skip-ingestion) RUN_INGESTION=0; shift ;;
    --skip-preprocessing) RUN_PREPROCESSING=0; shift ;;
    --skip-harmonization) RUN_HARMONIZATION=0; shift ;;
    --skip-comorbidity) RUN_COMORBIDITY=0; shift ;;
    --skip-gold) RUN_GOLD=0; shift ;;
    --skip-cascade) RUN_CASCADE=0; shift ;;
    --skip-prevalence) RUN_PREVALENCE=0; shift ;;
    --skip-reporting) RUN_REPORTING=0; shift ;;
    --publication) PUBLICATION="$2"; shift 2 ;;
    --after-job) EXTERNAL_DEPENDENCY="$2"; shift 2 ;;
    --hide-figure-titles) HIDE_FIGURE_TITLES=1; shift ;;
    --validation-only) VALIDATION_ONLY=1; shift ;;
    --skip-dataset-summary) RUN_DATASET_SUMMARY=0; shift ;;
    --run-site-cascade) RUN_SITE_CASCADE=1; shift ;;
    --run-features) RUN_FEATURES=1; shift ;;
    --run-training) RUN_TRAINING=1; shift ;;
    --run-threshold-comparison) RUN_THRESHOLD_COMPARISON=1; shift ;;
    --threshold-strategy)
      [[ $# -ge 2 ]] || { echo "--threshold-strategy requires a value" >&2; exit 2; }
      THRESHOLD_STRATEGY="$2"
      shift 2
      ;;
    --run-eskape) RUN_ESKAPE=1; shift ;;
    --run-all-figures) RUN_ALL_FIGURES=1; shift ;;
    --include-site-comparison-figures) RUN_SITE_COMPARISON_FIGURES=1; shift ;;
    --run-audit) RUN_AUDIT=1; shift ;;
    --run-readiness-audit) RUN_READINESS_AUDIT=1; shift ;;
    --run-publication-package)
      RUN_SITE_CASCADE=1
      RUN_FEATURES=1
      RUN_TRAINING=1
      RUN_THRESHOLD_COMPARISON=1
      RUN_ESKAPE=1
      RUN_ALL_FIGURES=1
      RUN_SITE_COMPARISON_FIGURES=1
      RUN_AUDIT=1
      RUN_READINESS_AUDIT=1
      shift
      ;;
    --eskape-targets)
      [[ $# -ge 2 ]] || { echo "--eskape-targets requires a value" >&2; exit 2; }
      split_csv "$2" ESKAPE_TARGETS
      shift 2
      ;;
    --delete-venv) DELETE_VENV=1; shift ;;
    --setup-only) SETUP_ONLY=1; shift ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --fix-stale-gold) FIX_STALE_GOLD=1; shift ;;
    --fix-stale-cascade) FIX_STALE_CASCADE=1; shift ;;
    --fix-stale)
      FIX_STALE_GOLD=1
      FIX_STALE_CASCADE=1
      shift
      ;;
    --force-rerun-existing) REUSE_EXISTING=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --allow-dirty-checkout) ALLOW_DIRTY_CHECKOUT=1; shift ;;
    --wait) WAIT_FOR_JOBS=1; shift ;;
    --monitor-interval)
      [[ $# -ge 2 ]] || { echo "--monitor-interval requires a value" >&2; exit 2; }
      MONITOR_INTERVAL="$2"
      shift 2
      ;;
    --status)
      [[ $# -ge 2 ]] || { echo "--status requires a job-id file" >&2; exit 2; }
      STATUS_FILE="$2"
      shift 2
      ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -n "${THRESHOLD_STRATEGY}" && "${THRESHOLD_STRATEGY}" != "validation_holdout" && "${THRESHOLD_STRATEGY}" != "grouped_oof" ]]; then
  echo "ERROR: --threshold-strategy must be validation_holdout or grouped_oof." >&2
  exit 2
fi

EXTERNAL_DEPENDENCY="${EXTERNAL_DEPENDENCY:-}"
[[ -z "${EXTERNAL_DEPENDENCY}" || "${EXTERNAL_DEPENDENCY}" =~ ^[0-9]+(:[0-9]+)*$ || ( "${DRY_RUN}" -eq 1 && "${EXTERNAL_DEPENDENCY}" == DRYRUN_* ) ]] || { echo "--after-job requires SLURM job IDs separated by colons" >&2; exit 2; }
# Descriptive name for the paper 1 profile (directional observation patterns); "paper1" is its internal name.
[[ "${PUBLICATION}" == directional-observation ]] && PUBLICATION=paper1
[[ "${PUBLICATION}" == all || "${PUBLICATION}" == paper1 || "${PUBLICATION}" == manuscripts ]] || { echo "--publication must be all, directional-observation (paper1) or manuscripts" >&2; exit 2; }
if [[ "${PUBLICATION}" != all ]]; then
  [[ "${PUBLICATION}" != paper1 ]] || RUN_PREVALENCE=0
  RUN_DATASET_SUMMARY=0
  # The wrapper schedules the named-asset audit after supplementary exports.
  if [[ "${RUN_AUDIT}" -eq 1 || "${RUN_READINESS_AUDIT}" -eq 1 ]]; then
    echo "Manuscript profiles use their final artifact audit; omit full-platform audit flags." >&2
    exit 2
  fi
fi
if [[ "${VALIDATION_ONLY}" -eq 1 ]]; then
  if [[ "${RUN_SITE_CASCADE}" -eq 1 || "${RUN_FEATURES}" -eq 1 || "${RUN_TRAINING}" -eq 1 || "${RUN_THRESHOLD_COMPARISON}" -eq 1 || "${RUN_ESKAPE}" -eq 1 || "${RUN_AUDIT}" -eq 1 || "${RUN_READINESS_AUDIT}" -eq 1 ]]; then
    echo "--validation-only cannot be combined with downstream analyses or site cascades." >&2
    exit 2
  fi
  RUN_PREVALENCE=0
  RUN_REPORTING=0
fi
if [[ "${RUN_SITE_CASCADE}" -eq 1 && "${RUN_CASCADE}" -eq 0 ]]; then
  echo "ERROR: --run-site-cascade requires cascade analysis, but --skip-cascade was also supplied." >&2
  echo "Remove --skip-cascade to regenerate site-cascade comparison artifacts, or omit --run-site-cascade for a combined-only output refresh." >&2
  exit 2
fi

if [[ -n "${PYTHON_BIN}" ]]; then
  PYTHON="${PYTHON_BIN}"
elif [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${PROJECT_ROOT}/.venv/bin/python"
elif [[ -x "${PROJECT_ROOT}/venv/bin/python" ]]; then
  PYTHON="${PROJECT_ROOT}/venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON="python"
else
  echo "ERROR: no python3 or python found in PATH." >&2
  exit 1
fi

if [[ -z "${VENV_SITE}" && -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  # Build path from the running Python's actual version_info — sysconfig can
  # return a stale cross-version path when the venv was previously created by
  # a different Python minor version.
  VENV_SITE="$(PYTHONNOUSERSITE=1 "${PROJECT_ROOT}/.venv/bin/python" -c \
    'import sys, os; print(os.path.join(sys.prefix, "lib",
     f"python{sys.version_info.major}.{sys.version_info.minor}",
     "site-packages"))' 2>/dev/null || true)"
fi

python_is_supported() {
  "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null
}

python_version_string() {
  "$1" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || printf 'unknown'
}

find_base_python() {
  local project_python="${PROJECT_ROOT}/.venv/bin/python"
  local candidates=()
  if [[ -n "${PYTHON_BIN}" && "${PYTHON_BIN}" != "${project_python}" ]]; then
    candidates+=("${PYTHON_BIN}")
  fi
  # Prefer PATH-resolved python3.12 first — on HPC clusters, Python is usually
  # made available via the module system or a shared PATH entry that works on
  # every node type (login, main, long, …).  Hardcoded absolute paths come last
  # because the same path may not exist on every partition.
  candidates+=(python3.12 python3 python
               /usr/bin/python3.12 /usr/local/bin/python3.12
               /opt/miniconda/bin/python3.12 /opt/miniconda3/bin/python3.12)

  local candidate resolved
  for candidate in "${candidates[@]}"; do
    if [[ "${candidate}" = /* ]]; then
      [[ -x "${candidate}" ]] || continue
      resolved="${candidate}"
    else
      resolved="$(command -v "${candidate}" 2>/dev/null || true)"
      [[ -n "${resolved}" ]] || continue
    fi
    if python_is_supported "${resolved}"; then
      printf '%s\n' "${resolved}"
      return 0
    fi
  done
  return 1
}

# Bootstrap the Python runtime before submitting any jobs. This is intentionally
# strict: if the runtime cannot be created, populated, and imported from the
# exact Python path that SLURM will run, the script exits before submitting any
# jobs. Submitting jobs against a missing/incomplete Python environment only
# produces a fast wall of failed jobs.
#
# Packages follow the requirement files on every submission. After each successful
# install the venv records a fingerprint of requirements-hpc.txt, requirements.txt,
# pyproject.toml and the Python version; when any of them changes (a new package
# such as shap, a moved version bound) the packages are installed into the existing
# venv. Only a missing venv, or one on an unsupported Python, is built from scratch
# (--delete-venv forces that); --skip-install uses the venv as it is.

REQUIREMENTS_STAMP="${PROJECT_ROOT}/.venv/.amr_requirements.sha256"
RUNTIME_IMPORTS='import pandas, pyarrow, scipy, sklearn, shap, amr_cascade_platform'

requirements_fingerprint() {
  local python="$1" file
  {
    for file in requirements-hpc.txt requirements.txt pyproject.toml; do
      if [[ -f "${PROJECT_ROOT}/${file}" ]]; then cat "${PROJECT_ROOT}/${file}"; fi
    done
    "${python}" -c 'import sys; print(sys.version)'
  } | "${python}" -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
}

recorded_fingerprint() {
  if [[ -f "${REQUIREMENTS_STAMP}" ]]; then cat "${REQUIREMENTS_STAMP}"; fi
}

# Validate with a clean environment: no PYTHONPATH, no user site-packages. This
# mirrors what compute nodes see inside each SLURM job wrapper. Pass /dev/stderr
# as the second argument to show why an import failed.
runtime_imports_ok() {
  PYTHONNOUSERSITE=1 "$1" -c "${RUNTIME_IMPORTS}" 2>"${2:-/dev/null}"
}

use_runtime() {
  local project_python="$1" state="$2"
  # From the running Python's version_info: sysconfig can return a stale path
  # when a venv was previously created by a different Python minor version.
  VENV_SITE="$(PYTHONNOUSERSITE=1 "${project_python}" -c \
    'import sys, os; print(os.path.join(sys.prefix, "lib",
     f"python{sys.version_info.major}.{sys.version_info.minor}",
     "site-packages"))')"
  PYTHON="$(readlink -f "${project_python}" 2>/dev/null || printf '%s' "${project_python}")"
  echo "Runtime ready (${state}): $("${project_python}" --version 2>&1)" >&2
  echo "Venv Python resolves to: ${PYTHON}" >&2
  echo "Package site-packages: ${VENV_SITE}" >&2
}

warn_if_jobs_use_the_venv() {
  command -v squeue >/dev/null 2>&1 || return 0
  local queued
  queued="$(squeue -h -u "${USER:-$(id -un)}" -o '%j' 2>/dev/null | grep -c '^amr_' || true)"
  if [[ "${queued:-0}" -gt 0 ]]; then
    echo "WARNING: ${queued} of your amr_* jobs are queued or running, and all of them use this venv." >&2
    echo "         Changing its packages under a running job can break it: cancel them first" >&2
    echo "         (scancel) unless you know they are unaffected." >&2
  fi
}

install_python_packages() {
  local venv_python="$1" requirements_file="$2"
  echo "Upgrading pip ..." >&2
  PYTHONNOUSERSITE=1 "${venv_python}" -m pip install --upgrade pip 2>&1 | tail -2 >&2 || true

  echo "Installing requirements from ${requirements_file} ..." >&2
  PYTHONNOUSERSITE=1 "${venv_python}" -m pip install -r "${requirements_file}" || {
    echo "" >&2
    echo "ERROR: pip install failed — likely no internet on this node." >&2
    echo "Run the script with 'bash' (not sbatch) from the login node." >&2
    return 1
  }

  echo "Installing project package ..." >&2
  PYTHONNOUSERSITE=1 "${venv_python}" -m pip install -e "${PROJECT_ROOT}" || {
    echo "ERROR: could not install project package." >&2
    return 1
  }
}

bootstrap_python_runtime() {
  local project_python="${PROJECT_ROOT}/.venv/bin/python"
  local requirements_file="${PROJECT_ROOT}/requirements-hpc.txt"

  if command -v git >/dev/null 2>&1 && git -C "${PROJECT_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
    git -C "${PROJECT_ROOT}" fetch --quiet 2>/dev/null || true
    local behind
    behind="$(git -C "${PROJECT_ROOT}" rev-list --count HEAD..@{u} 2>/dev/null || echo 0)"
    if [[ "${behind}" -gt 0 ]]; then
      echo "WARNING: local branch is ${behind} commit(s) behind upstream." >&2
      echo "         Run 'git pull' in ${PROJECT_ROOT} before submitting." >&2
    fi
  fi

  if [[ ! -f "${requirements_file}" ]]; then
    echo "ERROR: requirements-hpc.txt not found at ${requirements_file}." >&2
    return 1
  fi

  # An existing venv on a supported Python is updated in place, never deleted, so
  # a failed download leaves the working venv as it was.
  if [[ -x "${project_python}" ]] && python_is_supported "${project_python}"; then
    local wanted recorded
    wanted="$(requirements_fingerprint "${project_python}")"
    recorded="$(recorded_fingerprint)"
    # An empty fingerprint (it could not be computed) never counts as up to date.
    if [[ -n "${wanted}" && "${recorded}" == "${wanted}" ]] && runtime_imports_ok "${project_python}"; then
      use_runtime "${project_python}" "existing env, packages up to date"
      return 0
    fi
    if [[ "${SKIP_INSTALL}" -eq 1 ]]; then
      if runtime_imports_ok "${project_python}"; then
        if [[ -n "${recorded}" ]]; then
          echo "WARNING: --skip-install: the requirement files changed since packages were last installed into .venv." >&2
        else
          echo "WARNING: --skip-install: .venv has no record of an install from the current requirement files." >&2
        fi
        use_runtime "${project_python}" "existing env, not updated (--skip-install)"
        return 0
      fi
      echo "ERROR: --skip-install, but .venv fails the import check:" >&2
      runtime_imports_ok "${project_python}" /dev/stderr || true
      return 1
    fi
    if [[ -n "${recorded}" ]]; then
      echo "Requirement files changed since the last install: updating .venv packages ..." >&2
    else
      echo "Installing every package from ${requirements_file} into the existing .venv ..." >&2
    fi
    warn_if_jobs_use_the_venv
    install_python_packages "${project_python}" "${requirements_file}" || return 1
    echo "Validating imports (clean environment) ..." >&2
    if runtime_imports_ok "${project_python}" /dev/stderr; then
      printf '%s\n' "${wanted}" > "${REQUIREMENTS_STAMP}"
      use_runtime "${project_python}" "packages installed"
      return 0
    fi
    echo "ERROR: package import validation failed after updating .venv." >&2
    echo "       Rerun with --delete-venv to rebuild it from scratch." >&2
    return 1
  fi

  if [[ "${SKIP_INSTALL}" -eq 1 ]]; then
    echo "ERROR: --skip-install, but ${project_python} is missing or runs a Python older than 3.12." >&2
    return 1
  fi
  if [[ -e "${project_python}" ]]; then
    echo "Existing venv uses unsupported Python $(python_version_string "${project_python}"); rebuilding with Python >=3.12." >&2
  fi

  # Find a base Python (not the .venv itself — it is missing or unusable).
  local base_python=""
  base_python="$(find_base_python || true)"
  if [[ -z "${base_python}" ]]; then
    echo "ERROR: no Python >=3.12 found in PATH." >&2
    echo "       Tried: /usr/bin/python3.12, python3.12, python3, python." >&2
    echo "       Current python3: $(python3 --version 2>&1 || true)" >&2
    echo "       Pass --python-bin /usr/bin/python3.12 or the full path to the system Python 3.12." >&2
    return 1
  fi

  echo "Creating venv at ${PROJECT_ROOT}/.venv using $("${base_python}" --version 2>&1) ..." >&2
  rm -rf "${PROJECT_ROOT}/.venv"
  # No --copies: /scratch is mounted noexec so copied ELF binaries cannot run.
  # Without --copies, .venv/bin/python is a symlink to base_python which lives
  # on an exec filesystem and resolves correctly on every compute node.
  "${base_python}" -m venv "${PROJECT_ROOT}/.venv" || {
    echo "ERROR: could not create virtualenv using ${base_python}." >&2
    return 1
  }
  local venv_python="${project_python}"
  if [[ ! -x "${venv_python}" ]]; then
    echo "ERROR: virtualenv was created but ${venv_python} is not executable." >&2
    ls -la "${PROJECT_ROOT}/.venv/bin" >&2 || true
    return 1
  fi
  echo "Venv Python resolves to: $(readlink -f "${venv_python}" 2>/dev/null || printf '%s' "${venv_python}")" >&2

  install_python_packages "${venv_python}" "${requirements_file}" || return 1

  echo "Validating imports (clean environment) ..." >&2
  if runtime_imports_ok "${venv_python}" /dev/stderr; then
    requirements_fingerprint "${venv_python}" > "${REQUIREMENTS_STAMP}"
    use_runtime "${venv_python}" "new env"
    return 0
  fi
  echo "ERROR: package import validation failed after install." >&2
  return 1
}

# What bootstrap_python_runtime would do, without changing anything (--dry-run).
describe_python_runtime() {
  local project_python="${PROJECT_ROOT}/.venv/bin/python"
  if [[ "${DELETE_VENV}" -eq 1 ]]; then
    echo "[dry-run] Would rebuild .venv from scratch and install every package from requirements-hpc.txt."
  elif [[ -x "${project_python}" ]] && python_is_supported "${project_python}"; then
    local wanted
    wanted="$(requirements_fingerprint "${project_python}" || true)"
    if [[ -n "${wanted}" && "$(recorded_fingerprint)" == "${wanted}" ]]; then
      echo "[dry-run] .venv packages match the requirement files: nothing to install."
    elif [[ "${SKIP_INSTALL}" -eq 1 ]]; then
      echo "[dry-run] --skip-install: would use .venv as it is, although the requirement files changed."
    else
      echo "[dry-run] Would install or update .venv packages from requirements-hpc.txt."
    fi
  else
    echo "[dry-run] Would create .venv and install every package from requirements-hpc.txt."
  fi
}

if [[ "${DELETE_VENV}" -eq 1 && -d "${PROJECT_ROOT}/.venv" ]]; then
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would delete the existing venv at ${PROJECT_ROOT}/.venv." >&2
  else
    echo "Deleting existing venv at ${PROJECT_ROOT}/.venv ..." >&2
    rm -rf "${PROJECT_ROOT}/.venv"
    echo "Venv deleted." >&2
  fi
fi

if [[ -z "${STATUS_FILE}" && "${DRY_RUN}" -eq 0 ]]; then
  bootstrap_python_runtime || exit 1
fi

if [[ "${SETUP_ONLY}" -eq 1 ]]; then
  [[ "${DRY_RUN}" -eq 1 ]] && describe_python_runtime
  echo "Python runtime step done (--setup-only): no jobs submitted."
  exit 0
fi

CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
INGEST_MEM="${INGEST_MEM:-128G}"
PREPROCESS_MEM="${PREPROCESS_MEM:-256G}"
HARMONIZE_MEM="${HARMONIZE_MEM:-384G}"
COMORBIDITY_MEM="${COMORBIDITY_MEM:-256G}"
GOLD_MEM="${GOLD_MEM:-256G}"
CASCADE_MEM="${CASCADE_MEM:-512G}"
# Shard jobs re-run the pre-validation steps (cotesting filter, ER, regression,
# retained edges) and then validate their slice of ~40 edges at B=1000.
# Each shard takes ~4h (pre-validation replay) + ~20h (validation) ≈ 24h.
# Use 36h to be safe; the merge job is lightweight (~64G, 4h).
CASCADE_SHARD_NUM="${CASCADE_SHARD_NUM:-41}"
CASCADE_SHARD_MEM="${CASCADE_SHARD_MEM:-512G}"
CASCADE_SHARD_TIME="${CASCADE_SHARD_TIME:-36:00:00}"
CASCADE_MERGE_MEM="${CASCADE_MERGE_MEM:-64G}"
CASCADE_MERGE_TIME="${CASCADE_MERGE_TIME:-04:00:00}"
CASCADE_SITE_SHARD_NUM="${CASCADE_SITE_SHARD_NUM:-22}"
PREVALENCE_MEM="${PREVALENCE_MEM:-256G}"
FEATURE_MEM="${FEATURE_MEM:-512G}"
# 384G was exhausted on 2026-10-03 (training and the threshold comparison, both OOM-killed).
TRAINING_MEM="${TRAINING_MEM:-1024G}"
REPORT_MEM="${REPORT_MEM:-384G}"
ESKAPE_MEM="${ESKAPE_MEM:-512G}"
AUDIT_MEM="${AUDIT_MEM:-64G}"
READINESS_AUDIT_MEM="${READINESS_AUDIT_MEM:-32G}"

INGEST_TIME="${INGEST_TIME:-12:00:00}"
PREPROCESS_TIME="${PREPROCESS_TIME:-16:00:00}"
HARMONIZE_TIME="${HARMONIZE_TIME:-20:00:00}"
COMORBIDITY_TIME="${COMORBIDITY_TIME:-16:00:00}"
GOLD_TIME="${GOLD_TIME:-16:00:00}"
CASCADE_TIME="${CASCADE_TIME:-24:00:00}"
# long partition has Python 3.12 and sufficient wall-time for cascade/features/training/ESKAPE.
# Override with --cascade-partition or CASCADE_PARTITION=<name> if needed.
CASCADE_PARTITION="${CASCADE_PARTITION:-long}"
PREVALENCE_TIME="${PREVALENCE_TIME:-16:00:00}"
FEATURE_TIME="${FEATURE_TIME:-12:00:00}"
TRAINING_TIME="${TRAINING_TIME:-12:00:00}"
REPORT_TIME="${REPORT_TIME:-08:00:00}"
ESKAPE_TIME="${ESKAPE_TIME:-48:00:00}"
AUDIT_TIME="${AUDIT_TIME:-02:00:00}"
READINESS_AUDIT_TIME="${READINESS_AUDIT_TIME:-01:00:00}"

REPORT_FIGURE_ARGS=""
REPORT_PRESENTATION_ARGS=""
[[ "${HIDE_FIGURE_TITLES}" -eq 1 ]] && REPORT_PRESENTATION_ARGS="--hide-figure-titles"
CASCADE_EXTRA_ARGS=""
if [[ "${PUBLICATION}" != all ]]; then
  REPORT_FIGURE_ARGS="--publication ${PUBLICATION} --fail-on-missing-figures"
  CASCADE_EXTRA_ARGS="--skip-shap"
elif [[ "${RUN_ALL_FIGURES}" -eq 1 ]]; then
  REPORT_FIGURE_ARGS="--fail-on-missing-figures --figure cascade_directional --figure cascade_evidence_scatter --figure cascade_consequence_summary --figure operational_availability_suite --figure observation_coverage --figure descriptive_summaries --figure prevalence_shift_forest --figure prevalence_shift_curves --figure mnar_tipping_point --figure upstream_contribution_forest --figure downstream_trigger_forest --figure threshold_sensitivity --figure model_metrics_comparison --figure model_pr_curve --figure model_roc_curve --figure model_calibration --figure model_threshold_analysis --figure adjusted_model_shap --figure validation_diagnostics --figure er_landscape --figure mnar_prevalence_shift_distribution --figure validation_funnel --figure panel_bundling --figure temporal_stability --figure consort_diagram --figure dataset_characterization"
  if [[ "${RUN_SITE_CASCADE}" -eq 1 || "${RUN_SITE_COMPARISON_FIGURES}" -eq 1 ]]; then
    REPORT_FIGURE_ARGS="${REPORT_FIGURE_ARGS} --figure site_vs_combined_summary --figure cross_site_concordance"
  fi
  if [[ "${RUN_THRESHOLD_COMPARISON}" -eq 1 ]]; then
    REPORT_FIGURE_ARGS="${REPORT_FIGURE_ARGS} --figure threshold_strategy_comparison"
  fi
elif [[ "${RUN_THRESHOLD_COMPARISON}" -eq 1 ]]; then
  REPORT_FIGURE_ARGS="--fail-on-missing-figures --figure threshold_strategy_comparison"
fi

LOG_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${LOG_DIR}"

trim() {
  printf '%s' "$1" | sed -E 's/^ +//; s/ +$//'
}

slugify() {
  printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/_/g; s/^_+//; s/_+$//'
}

scope_dir_path() {
  local root="$1"
  local scope="$2"
  local site="${3:-}"
  local organism="${4:-}"
  local base
  if [[ "${scope}" == "site" && -n "${site}" ]]; then
    base="${root}/${site}"
  else
    base="${root}/combined"
  fi
  if [[ -n "${organism}" ]]; then
    base="${base}/organisms/$(slugify "${organism}")"
  fi
  printf '%s\n' "${base}"
}

STALE_BACKUP_DIR=""

# Moves a stale output directory aside rather than deleting it (reversible),
# to a single timestamped directory shared across every path moved in this
# invocation -- so one run's backups stay grouped, and nothing is silently
# lost the way `rm -rf` would.
backup_stale_dir() {
  local label="$1"
  local dir="$2"
  [[ -d "${dir}" ]] || return 0
  if [[ -z "${STALE_BACKUP_DIR}" ]]; then
    STALE_BACKUP_DIR="${PROJECT_ROOT}/stale_backup_$(date +%Y%m%d_%H%M%S)"
  fi
  local dest="${STALE_BACKUP_DIR}/${DATA_ROOT_DIR}/${label}"
  # --dry-run must never actually move anything: unlike job submission (which
  # --dry-run already makes safe by construction, since sbatch is simply never
  # called), a real mv here would silently mutate state on a call meant only
  # to preview one. Print the same target path a real run would use, without
  # touching the filesystem, so --dry-run --fix-stale is genuinely a no-op.
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "  [dry-run] would move aside: ${dir} -> ${dest}"
    return 0
  fi
  mkdir -p "$(dirname "${dest}")"
  mv "${dir}" "${dest}"
  echo "  moved aside: ${dir} -> ${dest}"
}

# Layered, opt-in stale-output check: gated by --fix-stale-gold/--fix-stale-cascade
# (or --fix-stale for both), off by default so a normal resubmission never moves
# anything. Runs once, before any job is submitted, over every organism x scope
# this invocation would actually touch (combined always; each site too when
# --run-site-cascade is set) -- the same scope_dir_path() used by the readiness
# checks below, so "what gets backed up" and "what gets checked as ready" can
# never drift apart.
fix_stale_outputs() {
  if [[ "${FIX_STALE_GOLD}" -ne 1 && "${FIX_STALE_CASCADE}" -ne 1 ]]; then
    return 0
  fi
  echo "Checking for stale gold/cascade output to move aside..."
  local organism organism_slug site scope_label gold_dir cascade_dir
  for raw_organism in "${ORGANISMS[@]}"; do
    organism="$(trim "${raw_organism}")"
    [[ -n "${organism}" ]] || continue
    organism_slug="$(slugify "${organism}")"

    if [[ "${FIX_STALE_GOLD}" -eq 1 ]]; then
      gold_dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/gold" combined "" "${organism}")"
      backup_stale_dir "gold/combined/organisms/${organism_slug}" "${gold_dir}"
    fi
    if [[ "${FIX_STALE_CASCADE}" -eq 1 ]]; then
      cascade_dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/cascade" combined "" "${organism}")"
      backup_stale_dir "cascade/combined/organisms/${organism_slug}" "${cascade_dir}"
    fi

    if [[ "${RUN_SITE_CASCADE}" -eq 1 ]]; then
      for raw_site in "${SITES[@]}"; do
        site="$(trim "${raw_site}")"
        [[ -n "${site}" ]] || continue
        if [[ "${FIX_STALE_GOLD}" -eq 1 ]]; then
          gold_dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/gold" site "${site}" "${organism}")"
          backup_stale_dir "gold/${site}/organisms/${organism_slug}" "${gold_dir}"
        fi
        if [[ "${FIX_STALE_CASCADE}" -eq 1 ]]; then
          cascade_dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/cascade" site "${site}" "${organism}")"
          backup_stale_dir "cascade/${site}/organisms/${organism_slug}" "${cascade_dir}"
        fi
      done
    fi
  done
  if [[ -n "${STALE_BACKUP_DIR}" ]]; then
    echo "Stale output backed up to: ${STALE_BACKUP_DIR}"
  else
    echo "No stale gold/cascade output found for the selected organisms/scopes."
  fi
}

bronze_ready() {
  local site="$1"
  [[ -e "${PROJECT_ROOT}/${DATA_ROOT_DIR}/bronze/${site}/cohort" &&
     -e "${PROJECT_ROOT}/${DATA_ROOT_DIR}/bronze/${site}/microbial_resistance" ]]
}

silver_ready() {
  local site="$1"
  [[ -e "${PROJECT_ROOT}/${DATA_ROOT_DIR}/silver/${site}/cohort.parquet" &&
     -e "${PROJECT_ROOT}/${DATA_ROOT_DIR}/silver/${site}/microbial_resistance.parquet" ]]
}

harmonized_ready() {
  local site
  for site in "${SITES[@]}"; do
    site="$(trim "${site}")"
    [[ -n "${site}" ]] || continue
    [[ -f "${PROJECT_ROOT}/${DATA_ROOT_DIR}/harmonized/site_aligned/${site}/cohort.parquet" &&
       -f "${PROJECT_ROOT}/${DATA_ROOT_DIR}/harmonized/site_aligned/${site}/microbial_resistance.parquet" ]] || return 1
  done
  [[ -f "${PROJECT_ROOT}/${DATA_ROOT_DIR}/harmonized/combined/cohort.parquet" &&
     -f "${PROJECT_ROOT}/${DATA_ROOT_DIR}/harmonized/combined/microbial_resistance.parquet" ]]
}

comorbidity_ready() {
  local site="$1"
  [[ -f "${PROJECT_ROOT}/${DATA_ROOT_DIR}/interim/${site}/feature_matrices/comorbidity_aggregated.parquet" ]]
}

gold_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/gold" "${scope}" "${site}" "${organism}")"
  [[ -f "${dir}/culture_episodes.parquet" &&
     -f "${dir}/culture_drug_episodes.parquet" &&
     -f "${dir}/drug_pair_episodes.parquet" &&
     -f "${dir}/testing_matrix.parquet" &&
     -f "${dir}/eligible_pairs.parquet" ]]
}

cascade_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/cascade" "${scope}" "${site}" "${organism}")"
  if [[ "${PUBLICATION}" == all ]] && grep -q '"explainability_requested": false' "${dir}/_SUCCESS.json" 2>/dev/null; then
    return 1
  fi
  # _SUCCESS.json is written last by the cascade job, only after every file is in
  # place, so a directory left by a killed job is never taken as finished.
  [[ -f "${dir}/retained_edges.parquet" &&
     -f "${dir}/edge_report.parquet" &&
     -f "${dir}/network_nodes.parquet" &&
     -f "${dir}/adjusted_model_shap_global.parquet" &&
     -f "${dir}/adjusted_model_shap_values.parquet" &&
     -f "${dir}/adjusted_model_shap_metadata.parquet" &&
     -f "${dir}/adjusted_model_shap_domain.parquet" &&
     -f "${dir}/cascade_summary.json" &&
     -f "${dir}/_SUCCESS.json" ]]
}

# Returns true when the shard merge step has written validation_results.parquet.
# This is the handoff point between the shard jobs and the main cascade job.
validation_merge_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/cascade" "${scope}" "${site}" "${organism}")"
  # The provenance record is written after the merged file; the merge itself
  # re-merges when the record does not match the current gold data, config and code.
  [[ -f "${dir}/validation_results.parquet" && -f "${dir}/validation_results.provenance.json" ]]
}

# Returns true when a specific shard parquet has already been written.
shard_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local shard_idx="$4"
  local shard_total="$5"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/cascade" "${scope}" "${site}" "${organism}")"
  local stem
  stem="${dir}/validation_shards/shard_$(printf '%04d' "${shard_idx}")_of_$(printf '%04d' "${shard_total}")"
  # A shard counts as done only with its provenance record; the shard script
  # itself recomputes one whose record does not match the current inputs.
  [[ -f "${stem}.parquet" && -f "${stem}.provenance.json" ]]
}

prevalence_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/prevalence_shift" "${scope}" "${site}" "${organism}")"
  [[ -f "${dir}/prevalence_shift.parquet" &&
     -f "${dir}/prevalence_mnar_sensitivity_curves.parquet" &&
     -f "${dir}/prevalence_mnar_tipping_points.parquet" &&
     -f "${dir}/prevalence_shift_summary.json" ]]
}

feature_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/features" "${scope}" "${site}" "${organism}")"
  [[ -f "${dir}/model_ready_pair_features.parquet" &&
     -f "${dir}/feature_build_summary.json" ]]
}

training_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/modeling/downstream_testing" "${scope}" "${site}" "${organism}")"
  [[ -f "${dir}/metrics.parquet" &&
     -f "${dir}/threshold_metrics.parquet" &&
     -f "${dir}/selected_thresholds.parquet" &&
     -f "${dir}/modeling_summary.json" &&
     -f "${dir}/logistic_regression_predictions.parquet" &&
     -f "${dir}/site__all_models/full/logistic_regression_coefficients.parquet" &&
     -f "${dir}/random_forest_predictions.parquet" &&
     -f "${dir}/xgboost_predictions.parquet" ]]
}

threshold_comparison_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/modeling/downstream_testing" "${scope}" "${site}" "${organism}")/threshold_strategy_comparison"
  [[ -f "${dir}/threshold_strategy_curves.parquet" &&
     -f "${dir}/threshold_strategy_selected.parquet" &&
     -f "${dir}/threshold_strategy_test_metrics.parquet" &&
     -f "${dir}/threshold_strategy_comparison_summary.json" ]]
}

dataset_summary_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${REPORTS_ROOT}" "${scope}" "${site}" "${organism}")"
  local presentation=false
  [[ "${HIDE_FIGURE_TITLES}" -eq 1 ]] && presentation=true
  grep -q "\"hide_figure_titles\": ${presentation}" "${dir}/dataset_summary/dataset_summary_manifest.json" 2>/dev/null || return 1
  [[ -f "${dir}/dataset_summary/dataset_summary_manifest.json" ]]
}

reporting_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir cascade_dir comparison_dir
  dir="$(scope_dir_path "${REPORTS_ROOT}" "${scope}" "${site}" "${organism}")"
  cascade_dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/cascade" "${scope}" "${site}" "${organism}")"
  comparison_dir="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/modeling/downstream_testing" "${scope}" "${site}" "${organism}")/threshold_strategy_comparison"
  if [[ "${PUBLICATION}" != all ]]; then
    local prevalence_input=""
    [[ "${PUBLICATION}" != manuscripts ]] || prevalence_input="$(scope_dir_path "${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/prevalence_shift" "${scope}" "${site}" "${organism}")/prevalence_shift.parquet"
    "${PYTHON}" - "${PROJECT_ROOT}" "${dir}/report_manifest.json" "${cascade_dir}/edge_report.parquet" "${HIDE_FIGURE_TITLES}" "${PUBLICATION}" "${prevalence_input}" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from amr_cascade_platform.reporting.paper1_profile import report_ready
inputs = (Path(sys.argv[6]), Path(sys.argv[6]).with_name("prevalence_mnar_sensitivity_curves.parquet")) if sys.argv[6] else ()
raise SystemExit(0 if report_ready(Path(sys.argv[2]), Path(sys.argv[3]), hide_titles=sys.argv[4] == "1", publication=sys.argv[5], additional_inputs=inputs, project_root=Path(sys.argv[1])) else 1)
PY
    return $?
  fi
  local presentation=false
  [[ "${HIDE_FIGURE_TITLES}" -eq 1 ]] && presentation=true
  grep -q "\"hide_figure_titles\": ${presentation}" "${dir}/report_manifest.json" 2>/dev/null || return 1
  [[ -f "${dir}/report_manifest.json" &&
     -f "${cascade_dir}/adjusted_model_shap_metadata.parquet" &&
     "${dir}/report_manifest.json" -nt "${cascade_dir}/adjusted_model_shap_metadata.parquet" ]] || return 1
  if [[ "${RUN_THRESHOLD_COMPARISON}" -eq 1 ]]; then
    [[ -f "${comparison_dir}/threshold_strategy_comparison_summary.json" &&
       "${dir}/report_manifest.json" -nt "${comparison_dir}/threshold_strategy_comparison_summary.json" ]] || return 1
    grep -q 'figure_threshold_strategy_comparison' "${dir}/report_manifest.json" || return 1
  fi
  return 0
}

scientific_audit_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${REPORTS_ROOT}" "${scope}" "${site}" "${organism}")"
  [[ -f "${dir}/cascade_traceability_audit.csv" &&
     -f "${dir}/pipeline_contract_audit.csv" &&
     -f "${dir}/scientific_qa_summary.json" ]]
}

publication_readiness_ready() {
  local scope="$1"
  local site="${2:-}"
  local organism="${3:-}"
  local dir
  dir="$(scope_dir_path "${REPORTS_ROOT}" "${scope}" "${site}" "${organism}")"
  [[ -f "${dir}/audits/publication_readiness_audit.json" &&
     -f "${dir}/audits/publication_readiness_audit.csv" &&
     -f "${dir}/audits/publication_readiness_audit.md" ]]
}

eskape_ready() {
  local scope="$1"
  local site="${2:-}"
  local target="$3"
  local scope_dir
  if [[ "${scope}" == "combined" ]]; then
    scope_dir="combined"
  else
    scope_dir="${site}"
  fi
  local target_slug dir
  target_slug="$(slugify "${target}")"
  dir="${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/eskape_validation/armd/${scope_dir}/organisms/${target_slug}"
  # _SUCCESS.json is written last by run_eskape_cascade_validation.py, listing this
  # target's artifacts and its per-target summary with their provenance, so a killed
  # or partial run is never reused.
  [[ -f "${dir}/eskape_existence_summary.csv" && -f "${dir}/_SUCCESS.json" ]]
}

eskape_merge_ready() {
  local scope="$1"
  local site="${2:-}"
  local dir
  if [[ "${scope}" == "combined" ]]; then
    dir="${TABLES_ROOT}/eskape/combined_armd"
  else
    dir="${TABLES_ROOT}/eskape/site_${site}"
  fi
  [[ -f "${dir}/eskape_cascade_comparison.csv" ]]
}

should_submit() {
  local deps="$1"
  shift
  if [[ "${REUSE_EXISTING}" -eq 0 ]]; then
    return 0
  fi
  if [[ -n "${deps}" ]]; then
    return 0
  fi
  "$@" && return 1
  return 0
}

skip_ready() {
  local label="$1"
  local msg="Ready; not submitting ${label}"
  echo "${msg}"
  # Skip decisions never produce a SLURM job, so they never get a .out/.err
  # file or a timeline entry -- this is the only persistent record that a
  # given stage was reused rather than recomputed on this invocation.
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "${msg}" >> "${LOG_DIR}/submission_decisions.log"
}

# Empty items are dropped: two empty job lists must give "", not ":", because a
# non-empty dependency string makes should_submit queue the stage and everything after it.
join_colon() {
  local joined="" item
  for item in "$@"; do
    [[ -n "${item}" ]] && joined="${joined:+${joined}:}${item}"
  done
  printf '%s' "${joined}"
}

dependency_arg() {
  if [[ $# -eq 0 ]]; then
    return 0
  fi
  local ids=()
  local id
  for id in "$@"; do
    [[ -n "${id}" ]] && ids+=("${id}")
  done
  [[ "${#ids[@]}" -eq 0 ]] && return 0
  printf '%s' "--dependency=afterok:$(join_colon "${ids[@]}")"
}

# bootstrap_python_runtime() {
#   local project_python="${PROJECT_ROOT}/.venv/bin/python"
#   local requirements_file="${PROJECT_ROOT}/requirements-hpc.txt"

#   # Warn if there are unpulled upstream commits so the user knows to git pull
#   # before submitting.  Non-fatal — some HPC scratch dirs are not git repos.
#   if command -v git >/dev/null 2>&1 && git -C "${PROJECT_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
#     git -C "${PROJECT_ROOT}" fetch --quiet 2>/dev/null || true
#     local behind
#     behind="$(git -C "${PROJECT_ROOT}" rev-list --count HEAD..@{u} 2>/dev/null || echo 0)"
#     if [[ "${behind}" -gt 0 ]]; then
#       echo "WARNING: local branch is ${behind} commit(s) behind upstream." >&2
#       echo "         Run 'git pull' in ${PROJECT_ROOT} before submitting to pick up memory fixes." >&2
#     fi
#   fi

#   if [[ ! -f "${requirements_file}" ]]; then
#     echo "WARNING: requirements-hpc.txt not found at ${requirements_file}; skipping venv bootstrap." >&2
#     return 0
#   fi

#   if [[ ! -x "${project_python}" ]]; then
#     echo "Creating repo-local virtualenv at ${PROJECT_ROOT}/.venv ..." >&2
#     "${PYTHON}" -m venv "${PROJECT_ROOT}/.venv"
#   fi

#   PYTHON="${project_python}"
#   echo "Using repo-local virtualenv: ${PYTHON}" >&2

#   local ok
#   ok="$("${PYTHON}" -c 'import pandas, pyarrow, scipy, sklearn; print("ok")' 2>/dev/null || echo "missing")"
#   if [[ "${ok}" != "ok" ]]; then
#     echo "Installing HPC dependencies into ${PROJECT_ROOT}/.venv ..." >&2
#     "${PYTHON}" -m pip install --upgrade pip -q
#     "${PYTHON}" -m pip install -r "${requirements_file}" -q
#   fi

#   # Verify the project package itself is importable.
#   "${PYTHON}" -c 'import amr_cascade_platform' 2>/dev/null || {
#     echo "Installing project package (editable) ..." >&2
#     "${PYTHON}" -m pip install -e "${PROJECT_ROOT}" -q
#   }

#   echo "Python runtime ready: $("${PYTHON}" --version 2>&1)" >&2
# }

submit_job() {
  local name="$1"
  local time_limit="$2"
  local mem="$3"
  local deps_raw="$4"
  shift 4
  local command="$*"
  local deps=()
  if [[ -n "${deps_raw}" ]]; then
    IFS=':' read -r -a deps <<< "${deps_raw}"
  fi
  local args=(
    --parsable
    --partition="${PARTITION}"
    --job-name="${name}"
    --output="${LOG_DIR}/${name}_%j.out"
    --error="${LOG_DIR}/${name}_%j.err"
    --nodes=1
    --ntasks=1
    --cpus-per-task="${CPUS_PER_TASK}"
    --mem="${mem}"
    --time="${time_limit}"
    --kill-on-invalid-dep=yes
  )
  local dep_arg
  dep_arg="$(dependency_arg "${deps[@]}")"
  [[ -n "${dep_arg}" ]] && args+=("${dep_arg}")
  # Keep every job off nodes named in AMR_SBATCH_EXCLUDE (e.g. "hpc-node11,hpc-node12").
  [[ -n "${AMR_SBATCH_EXCLUDE:-}" ]] && args+=(--exclude="${AMR_SBATCH_EXCLUDE}")
  # Jobs run the venv Python directly.  The venv is the source of truth for
  # both the interpreter and the packages — no PATH detection needed at runtime.
  # If the venv symlink is broken on a node (meaning the base Python used to
  # create it doesn't exist there), the fix is to delete the venv and rerun
  # with --python-bin pointing to a python3.12 that exists on all node types.
  args+=(--wrap "cd '${PROJECT_ROOT}' && export PYTHONNOUSERSITE=1 && export MPLCONFIGDIR='${PROJECT_ROOT}/.cache/matplotlib' && mkdir -p \"\${MPLCONFIGDIR}\" && export AMR_CASCADE_PYTHON='${PROJECT_ROOT}/.venv/bin/python' && export AMR_CASCADE_EXPECTED_CODE='${CODE_IDENTITY}' && \"\${AMR_CASCADE_PYTHON}\" scripts/check_python_runtime.py || { echo \"ERROR: start-up check failed on \$(hostname) (see above): a broken venv (\${AMR_CASCADE_PYTHON}) or a checkout changed since submission.\" >&2; echo \"For a broken venv: delete it and rerun with --python-bin pointing to a python3.12 that exists on all nodes.\" >&2; exit 127; } && export PYTHONUNBUFFERED=1 && export OMP_NUM_THREADS='${CPUS_PER_TASK}' && export OPENBLAS_NUM_THREADS='${CPUS_PER_TASK}' && export MKL_NUM_THREADS='${CPUS_PER_TASK}' && ${command}")

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf 'sbatch' >&2
    printf ' %q' "${args[@]}" >&2
    printf '\n' >&2
    printf 'DRYRUN_%s\n' "${name}"
    return 0
  fi
  sbatch "${args[@]}"
}

submitted_jobs=()
site_terminal_jobs=()
comorbidity_jobs=()

wait_for_jobs() {
  local job_ids=("$@")
  [[ "${#job_ids[@]}" -eq 0 ]] && return 0
  local job_csv
  job_csv="$(IFS=,; printf '%s' "${job_ids[*]}")"

  # Per-poll event log file (one per --wait invocation).
  local event_log="${LOG_DIR}/pipeline_$(date '+%Y%m%d_%H%M%S').events.log"
  echo
  echo "Watching ${#job_ids[@]} job(s). Polling every ${MONITOR_INTERVAL}s."
  echo "Live stage events are also written to: ${event_log}"
  echo "Press Ctrl-C to stop watching; jobs continue to run in SLURM."
  echo

  # Helper: emit one event line to both stdout and the events log file.
  emit() {
    local ts
    ts="$(date '+%Y-%m-%d %H:%M:%S')"
    printf '[%s] %s\n' "${ts}" "$*" | tee -a "${event_log}"
  }

  # Build job-id -> job-name map once (best effort; sacct may lag at submit).
  declare -A jobname
  if command -v sacct >/dev/null 2>&1; then
    local jid jn
    while IFS='|' read -r jid jn; do
      [[ -z "${jid}" || "${jid}" =~ \.(batch|extern|[0-9]+)$ ]] && continue
      jobname["${jid}"]="${jn}"
    done < <(sacct -j "${job_csv}" --format=JobID,JobName --parsable2 --noheader 2>/dev/null)
  fi
  # Fill any gaps with the raw job ID so emit() always has a label.
  local id
  for id in "${job_ids[@]}"; do
    [[ -n "${jobname[${id}]:-}" ]] || jobname["${id}"]="${id}"
  done

  declare -A prev_state
  for id in "${job_ids[@]}"; do
    prev_state["${id}"]="PENDING"
  done

  emit "WATCHING ${#job_ids[@]} job(s): ${job_csv}"

  local poll_count=0
  while true; do
    poll_count=$((poll_count + 1))
    declare -A curr_state
    # Query current state for every job in one batch call.
    if command -v sacct >/dev/null 2>&1; then
      while IFS='|' read -r jid st; do
        [[ -z "${jid}" || "${jid}" =~ \.(batch|extern|[0-9]+)$ ]] && continue
        curr_state["${jid}"]="${st}"
      done < <(sacct -j "${job_csv}" --format=JobID,State --parsable2 --noheader 2>/dev/null)
    fi

    # Detect state transitions for each tracked job and emit events.
    local active=0
    for id in "${job_ids[@]}"; do
      local prev="${prev_state[${id}]}"
      local curr="${curr_state[${id}]:-${prev}}"
      local name="${jobname[${id}]}"
      if [[ "${prev}" != "${curr}" ]]; then
        case "${curr}" in
          RUNNING)
            emit "STARTED   ${name}   (jobid=${id})"
            ;;
          COMPLETED)
            local elapsed
            elapsed="$(sacct -j "${id}" --format=Elapsed --noheader -P 2>/dev/null \
              | awk 'NR==1 && $0 != "" {print; exit}')"
            emit "FINISHED  ${name}   (jobid=${id}, elapsed ${elapsed:-unknown})"
            ;;
          FAILED|CANCELLED|TIMEOUT|NODE_FAIL|PREEMPTED|BOOT_FAIL|OUT_OF_MEMORY)
            emit "FAILED    ${name}   (jobid=${id}, state=${curr})"
            ;;
          *)
            emit "STATE     ${name}   (jobid=${id}) ${prev} -> ${curr}"
            ;;
        esac
        prev_state["${id}"]="${curr}"
      fi
      case "${curr}" in
        PENDING|RUNNING|CONFIGURING|SUSPENDED|REQUEUED) active=$((active + 1)) ;;
      esac
    done

    if [[ "${active}" -eq 0 ]]; then
      emit "ALL DONE  every job has left the active queue."
      break
    fi

    # Periodic summary line so the user knows the watcher is alive even
    # when nothing has transitioned. Default: every 10 polls (~10 minutes
    # at the default poll interval).
    if [[ "${poll_count}" -eq 1 || $((poll_count % 10)) -eq 0 ]]; then
      emit "SUMMARY   ${active} of ${#job_ids[@]} job(s) still active (poll #${poll_count})"
    fi

    sleep "${MONITOR_INTERVAL}"
  done
}

report_final_states() {
  local job_ids=("$@")
  [[ "${#job_ids[@]}" -eq 0 ]] && return 0
  local job_csv
  job_csv="$(IFS=,; printf '%s' "${job_ids[*]}")"
  echo
  echo "Pipeline stage timeline (per-job submit/start/end times and final state):"
  if ! command -v sacct >/dev/null 2>&1; then
    echo "(sacct not on PATH; run manually: sacct -j ${job_csv})"
    return 0
  fi
  # Build a timeline log file path with the current timestamp so each
  # status report saves to its own file (avoids clobbering on re-attach).
  local timeline_file="${LOG_DIR}/pipeline_$(date '+%Y%m%d_%H%M%S').timeline.log"
  # Strip .batch/.extern step rows; keep only top-level job rows.
  # Print to stdout and tee to the timeline log so a dropped session still
  # leaves the timing record on disk.
  {
    printf '# Pipeline timeline generated %s\n' "$(date '+%Y-%m-%d %H:%M:%S')"
    printf '# Job IDs: %s\n' "${job_csv}"
    sacct -j "${job_csv}" --format=JobID,JobName%30,Submit,Start,End,Elapsed,State --noheader \
      | awk '$1 !~ /\.(batch|extern|[0-9]+)$/ {print}'
  } | tee "${timeline_file}"
  echo
  echo "Timeline saved to: ${timeline_file}"
  echo
  local bad
  bad="$(sacct -j "${job_csv}" --format=JobID,State --parsable2 --noheader \
    | awk -F'|' '$1 !~ /\.(batch|extern|[0-9]+)$/ && $2 != "COMPLETED" && $2 != "RUNNING" && $2 != "PENDING" {print $1 "|" $2}')"
  if [[ -n "${bad}" ]]; then
    echo "WARNING: one or more jobs did not complete cleanly:"
    printf '  %s\n' ${bad}
    return 1
  fi
  echo "All jobs completed successfully."
  return 0
}

load_status_file() {
  local file="$1"
  [[ -f "${file}" ]] || { echo "Status file not found: ${file}" >&2; exit 2; }
  local id
  while IFS= read -r line || [[ -n "${line}" ]]; do
    id="$(printf '%s' "${line}" | sed -E 's/[[:space:]]+//g')"
    [[ -z "${id}" || "${id}" == \#* ]] && continue
    submitted_jobs+=("${id}")
  done < "${file}"
}

submit_or_skip() {
  local label="$1"
  local ready_func="$2"
  local deps="$3"
  local job_name="$4"
  local time_limit="$5"
  local mem="$6"
  shift 6
  if should_submit "${deps}" ${ready_func}; then
    submit_job "${job_name}" "${time_limit}" "${mem}" "${deps}" "$@"
  else
    skip_ready "${label}" >&2
    printf '\n'
  fi
}

if [[ -n "${STATUS_FILE}" ]]; then
  echo "Reading job IDs from ${STATUS_FILE}..."
  load_status_file "${STATUS_FILE}"
  echo "Loaded ${#submitted_jobs[@]} job ID(s)."
  if report_final_states "${submitted_jobs[@]}"; then
    exit 0
  else
    exit 1
  fi
fi

echo "Submitting AMR pipeline DAG"
echo "Project root: ${PROJECT_ROOT}"
echo "Venv Python (jobs use): ${PROJECT_ROOT}/.venv/bin/python -> $(readlink -f "${PROJECT_ROOT}/.venv/bin/python" 2>/dev/null || echo "unresolved")"
echo "Runtime Python: ${PYTHON}"
echo "Sites: ${SITES[*]}"
echo "Organisms: ${ORGANISMS[*]}"
echo "Partition: ${PARTITION}"
echo "Site cascade: ${RUN_SITE_CASCADE}"
echo "Features: ${RUN_FEATURES}"
echo "Training: ${RUN_TRAINING}"
echo "Threshold-strategy comparison: ${RUN_THRESHOLD_COMPARISON}"
echo "Threshold strategy: ${THRESHOLD_STRATEGY:-configured default}"
echo "ESKAPE: ${RUN_ESKAPE}"
echo "All report figures: ${RUN_ALL_FIGURES}"
echo "Site-comparison figures: ${RUN_SITE_COMPARISON_FIGURES}"
echo "Scientific audit: ${RUN_AUDIT}"
# Manuscript tooling (paper-facing audits, supplementary tables, packaging) is not part of the public repository:
# its stages run only where those scripts exist, so the pipeline itself never depends on them.
if [[ "${RUN_READINESS_AUDIT}" -eq 1 && ! -f scripts/run_publication_readiness_audit.py ]]; then
  echo "Publication readiness audit: skipped (scripts/run_publication_readiness_audit.py is not in this checkout)"
  RUN_READINESS_AUDIT=0
fi
echo "Publication readiness audit: ${RUN_READINESS_AUDIT}"
echo "Reuse existing outputs: ${REUSE_EXISTING}"
echo "Wait for completion: ${WAIT_FOR_JOBS}"

# --force-rerun-existing reaches the validation shard and merge scripts too:
# without it they reuse a shard or merged result whose provenance fingerprint
# matches the current gold data, configuration and code (and recompute any other).
VALIDATION_OVERWRITE_ARG=""
[[ "${REUSE_EXISTING}" -eq 0 ]] && VALIDATION_OVERWRITE_ARG=" --overwrite"

# Record the exact package versions this submission runs with.
if [[ "${DRY_RUN}" -eq 0 && -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  mkdir -p "${PROJECT_ROOT}/logs"
  ENVIRONMENT_LOCK="${PROJECT_ROOT}/logs/environment_lock_$(date +%Y%m%d_%H%M%S).txt"
  PYTHONNOUSERSITE=1 "${PROJECT_ROOT}/.venv/bin/python" -m pip freeze > "${ENVIRONMENT_LOCK}" 2>/dev/null \
    && echo "Environment lock: ${ENVIRONMENT_LOCK}" || echo "WARNING: could not write the environment lock file" >&2
fi

# The code every job of this submission must run: the commit, plus a hash of any
# uncommitted change (provenance.code_identity). Each job compares its checkout
# with it at start-up (scripts/check_python_runtime.py), so an edit made while
# jobs wait in the queue stops the next job at once instead of mixing code
# versions within one run -- or leaving the shard merge to refuse days later.
CODE_IDENTITY=""
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  CODE_IDENTITY="$(cd "${PROJECT_ROOT}" && PYTHONNOUSERSITE=1 "${PROJECT_ROOT}/.venv/bin/python" -c \
    'import sys; sys.path.insert(0, "src"); from amr_cascade_platform.core.utils.provenance import code_identity; print(code_identity("."))' \
    2>/dev/null || true)"
fi
echo "Code identity: ${CODE_IDENTITY:-unavailable}"
if [[ "${CODE_IDENTITY}" == *"+dirty."* && "${ALLOW_DIRTY_CHECKOUT}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
  echo "ERROR: src/, scripts/ or configs/ differ from commit ${CODE_IDENTITY%%+*} (uncommitted or untracked files)." >&2
  echo "Commit the changes and check out that commit here, so every result traces to one commit;" >&2
  echo "or pass --allow-dirty-checkout to submit this working tree as it is." >&2
  exit 2
fi

# Where the selected environment writes: its data_root must be the one this script
# checks (--data-root), and its reporting folders are where the report readiness
# checks look and where ESKAPE summaries go. Test environments redirect the
# reporting folders (e.g. test_dataset/outputs/...), so hardcoding outputs/ would
# send a test run's files into -- or take them for -- the production folders.
ENV_DATA_ROOT=""
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
  env_layout="$(cd "${PROJECT_ROOT}" && PYTHONNOUSERSITE=1 "${PROJECT_ROOT}/.venv/bin/python" -c '
import sys
from pathlib import Path
sys.path.insert(0, "src")
from amr_cascade_platform.core.config.config_loader import ConfigLoader
s = ConfigLoader(Path(".").resolve()).load(sys.argv[1])
print("|".join([s.environment.data_root, s.reporting.tables_dir, s.reporting.reports_dir]))
' "${ENV_NAME}" 2>/dev/null || true)"
  if [[ -n "${env_layout}" ]]; then
    IFS='|' read -r ENV_DATA_ROOT env_tables_dir env_reports_dir <<< "${env_layout}"
    TABLES_ROOT="${PROJECT_ROOT}/${env_tables_dir%/}"
    REPORTS_ROOT="${PROJECT_ROOT}/${env_reports_dir%/}"
  fi
fi
if [[ -z "${ENV_DATA_ROOT}" && "${ENV_NAME}" != "hpc" ]]; then
  echo "ERROR: could not read configs/environments/${ENV_NAME}.yaml with ${PROJECT_ROOT}/.venv/bin/python;" >&2
  echo "the readiness checks need that environment's data and output folders." >&2
  exit 2
fi
if [[ -n "${ENV_DATA_ROOT}" && "${ENV_DATA_ROOT%/}" != "${DATA_ROOT_DIR%/}" ]]; then
  echo "ERROR: --env ${ENV_NAME} uses data_root '${ENV_DATA_ROOT}', but --data-root is '${DATA_ROOT_DIR}'." >&2
  echo "Pass --data-root ${ENV_DATA_ROOT}: every stage reads and writes under the environment's data_root." >&2
  exit 2
fi
echo "Environment ${ENV_NAME}: data ${PROJECT_ROOT}/${DATA_ROOT_DIR}, tables ${TABLES_ROOT}, reports ${REPORTS_ROOT}"

fix_stale_outputs

publication_terminal_jobs=()

for raw_site in "${SITES[@]}"; do
  site="$(trim "${raw_site}")"
  [[ -n "${site}" ]] || continue
  site_slug="$(slugify "${site}")"
  deps="${EXTERNAL_DEPENDENCY}"

  if [[ "${RUN_INGESTION}" -eq 1 ]]; then
    if should_submit "${deps}" bronze_ready "${site}"; then
      ingest_job="$(
        submit_job "amr_${site_slug}_ingest" "${INGEST_TIME}" "${INGEST_MEM}" "${deps}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_ingestion.py --env ${ENV_NAME} --site '${site}' --source-layer raw"
      )"
      echo "Ingestion ${site}: ${ingest_job}"
      submitted_jobs+=("${ingest_job}")
      deps="${ingest_job}"
    else
      skip_ready "ingestion ${site}"
    fi
  fi

  if [[ "${RUN_PREPROCESSING}" -eq 1 ]]; then
    if should_submit "${deps}" silver_ready "${site}"; then
      preprocess_job="$(
        submit_job "amr_${site_slug}_preprocess" "${PREPROCESS_TIME}" "${PREPROCESS_MEM}" "${deps}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_preprocessing.py --env ${ENV_NAME} --site '${site}'"
      )"
      echo "Preprocessing ${site}: ${preprocess_job}"
      submitted_jobs+=("${preprocess_job}")
      deps="${preprocess_job}"
    else
      skip_ready "preprocessing ${site}"
    fi
  fi

  [[ -n "${deps}" ]] && site_terminal_jobs+=("${deps}")
done

harmonize_deps="$(join_colon "${site_terminal_jobs[@]}")"
if [[ "${RUN_HARMONIZATION}" -eq 1 ]]; then
  harmonize_command="\"\${AMR_CASCADE_PYTHON}\" scripts/run_harmonization.py --env \${ENV_NAME}"
  for raw_site in "${SITES[@]}"; do
    site="$(trim "${raw_site}")"
    [[ -n "${site}" ]] && harmonize_command+=" --site '${site}'"
  done
  if should_submit "${harmonize_deps}" harmonized_ready; then
    harmonize_job="$(
      submit_job "amr_harmonize" "${HARMONIZE_TIME}" "${HARMONIZE_MEM}" "${harmonize_deps}" "${harmonize_command}"
    )"
    echo "Harmonization: ${harmonize_job}"
    submitted_jobs+=("${harmonize_job}")
    common_dep="${harmonize_job}"
  else
    skip_ready "harmonization"
    common_dep="${EXTERNAL_DEPENDENCY}"
  fi
else
  common_dep="$(join_colon "${harmonize_deps}" "${EXTERNAL_DEPENDENCY}")"
fi

if [[ "${RUN_COMORBIDITY}" -eq 1 && "${RUN_FEATURES}" -eq 1 ]]; then
  for raw_site in "${SITES[@]}"; do
    site="$(trim "${raw_site}")"
    [[ -n "${site}" ]] || continue
    site_slug="$(slugify "${site}")"
    if should_submit "${common_dep}" comorbidity_ready "${site}"; then
      comorbidity_job="$(
        submit_job "amr_${site_slug}_comorbidity" "${COMORBIDITY_TIME}" "${COMORBIDITY_MEM}" "${common_dep}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/pre_aggregate_comorbidities.py --env ${ENV_NAME} --site '${site}' --min-coverage 0.8"
      )"
      echo "Comorbidity ${site}: ${comorbidity_job}"
      submitted_jobs+=("${comorbidity_job}")
      comorbidity_jobs+=("${comorbidity_job}")
    else
      skip_ready "comorbidity ${site}"
    fi
  done
fi

for raw_organism in "${ORGANISMS[@]}"; do
  organism="$(trim "${raw_organism}")"
  [[ -n "${organism}" ]] || continue
  organism_slug="$(slugify "${organism}")"
  organism_prefix="amr_${organism_slug}"

  site_cascade_jobs=()
  if [[ "${RUN_SITE_CASCADE}" -eq 1 ]]; then
    for raw_site in "${SITES[@]}"; do
      site="$(trim "${raw_site}")"
      [[ -n "${site}" ]] || continue
      site_slug="$(slugify "${site}")"
      site_dep="${common_dep}"
      if [[ "${RUN_GOLD}" -eq 1 ]]; then
        if should_submit "${site_dep}" gold_ready "site" "${site}" "${organism}"; then
          site_gold_job="$(
            submit_job "${organism_prefix}_${site_slug}_gold" "${GOLD_TIME}" "${GOLD_MEM}" "${site_dep}" \
              "\"\${AMR_CASCADE_PYTHON}\" scripts/run_gold.py --env ${ENV_NAME} --source-scope site --site '${site}' --organism '${organism}'"
          )"
          echo "Site gold ${site} | ${organism}: ${site_gold_job}"
          submitted_jobs+=("${site_gold_job}")
          site_dep="${site_gold_job}"
        else
          skip_ready "site gold ${site} | ${organism}"
        fi
      fi
      if [[ "${RUN_CASCADE}" -eq 1 ]]; then
        if should_submit "${site_dep}" cascade_ready "site" "${site}" "${organism}"; then
          # Unsharded site-scope validation was observed to need ~85-125h serially
          # (854/815/724 retained edges across the three known sites) against a 24h
          # CASCADE_TIME allocation -- it was killed by SLURM's time limit every time.
          # Mirror the combined-scope shard/merge split: run_cascade_validation_shard.py
          # and merge_cascade_validation_shards.py already accept --gold-scope site
          # --site, so this reuses the same scripts, just scoped per site.
          site_shard_total="${CASCADE_SITE_SHARD_NUM}"
          site_shard_jobs=()
          for site_shard_idx in $(seq 0 $((site_shard_total - 1))); do
            if should_submit "${site_dep}" shard_ready "site" "${site}" "${organism}" "${site_shard_idx}" "${site_shard_total}"; then
              site_shard_job="$(
                PARTITION="${CASCADE_PARTITION}"
                submit_job "${organism_prefix}_${site_slug}_cval_s${site_shard_idx}" "${CASCADE_SHARD_TIME}" "${CASCADE_SHARD_MEM}" "${site_dep}" \
                  "\"\${AMR_CASCADE_PYTHON}\" scripts/run_cascade_validation_shard.py --env ${ENV_NAME} --gold-scope site --site '${site}' --organism '${organism}' --shard-index ${site_shard_idx} --shard-total ${site_shard_total}${VALIDATION_OVERWRITE_ARG}"
              )"
              echo "  Site cascade shard ${site_shard_idx}/${site_shard_total} ${site} | ${organism}: ${site_shard_job}"
              submitted_jobs+=("${site_shard_job}")
              site_shard_jobs+=("${site_shard_job}")
            else
              skip_ready "site cascade shard ${site_shard_idx}/${site_shard_total} ${site} | ${organism}"
            fi
          done

          site_shard_dep="$(join_colon "${site_shard_jobs[@]}")"
          if should_submit "${site_shard_dep}" validation_merge_ready "site" "${site}" "${organism}"; then
            site_merge_job="$(
              PARTITION="${CASCADE_PARTITION}"
              submit_job "${organism_prefix}_${site_slug}_cval_merge" "${CASCADE_MERGE_TIME}" "${CASCADE_MERGE_MEM}" "${site_shard_dep}" \
                "\"\${AMR_CASCADE_PYTHON}\" scripts/merge_cascade_validation_shards.py --env ${ENV_NAME} --gold-scope site --site '${site}' --organism '${organism}' --shard-total ${site_shard_total}${VALIDATION_OVERWRITE_ARG}"
            )"
            echo "Site cascade validation merge ${site} | ${organism}: ${site_merge_job}"
            submitted_jobs+=("${site_merge_job}")
            site_dep="${site_merge_job}"
          else
            skip_ready "site cascade validation merge ${site} | ${organism}"
          fi

          site_cascade_job="$(
            PARTITION="${CASCADE_PARTITION}"
            submit_job "${organism_prefix}_${site_slug}_cascade" "${CASCADE_TIME}" "${CASCADE_MEM}" "${site_dep}" \
              "\"\${AMR_CASCADE_PYTHON}\" scripts/run_cascade_analysis.py --env ${ENV_NAME} --gold-scope site --site '${site}' --organism '${organism}' ${CASCADE_EXTRA_ARGS}"
          )"
          echo "Site cascade ${site} | ${organism}: ${site_cascade_job}"
          submitted_jobs+=("${site_cascade_job}")
          site_cascade_jobs+=("${site_cascade_job}")
        else
          skip_ready "site cascade ${site} | ${organism}"
        fi
      fi
    done
  fi

  combined_dep="${common_dep}"
  if [[ "${RUN_GOLD}" -eq 1 ]]; then
    if should_submit "${combined_dep}" gold_ready "combined" "" "${organism}"; then
      combined_gold_job="$(
        submit_job "${organism_prefix}_gold" "${GOLD_TIME}" "${GOLD_MEM}" "${combined_dep}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_gold.py --env ${ENV_NAME} --source-scope combined --organism '${organism}'"
      )"
      echo "Combined gold ${organism}: ${combined_gold_job}"
      submitted_jobs+=("${combined_gold_job}")
      combined_dep="${combined_gold_job}"
    else
      skip_ready "combined gold ${organism}"
    fi
  fi

  # Describe the dataset as soon as the combined gold layer exists -- cohort,
  # eligibility and observation structure, covariate coverage, antibiogram --
  # ahead of the cascade and validation jobs. Nothing downstream waits on it.
  if [[ "${RUN_REPORTING}" -eq 1 && "${RUN_DATASET_SUMMARY}" -eq 1 ]]; then
    if should_submit "${combined_dep}" dataset_summary_ready "combined" "" "${organism}"; then
      dataset_summary_job="$(
        submit_job "${organism_prefix}_dataset_summary" "${REPORT_TIME}" "${REPORT_MEM}" "${combined_dep}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_dataset_summary.py --env ${ENV_NAME} --scope combined --organism '${organism}' --figure-format png --figure-format pdf --figure-format html ${REPORT_PRESENTATION_ARGS}"
      )"
      echo "Dataset summary ${organism}: ${dataset_summary_job}"
      submitted_jobs+=("${dataset_summary_job}")
    else
      skip_ready "dataset summary ${organism}"
    fi
  fi

  cascade_dep="${combined_dep}"
  if [[ "${RUN_CASCADE}" -eq 1 ]]; then
    cascade_ready_check=cascade_ready
    [[ "${VALIDATION_ONLY}" -eq 1 ]] && cascade_ready_check=validation_merge_ready
    if should_submit "${cascade_dep}" "${cascade_ready_check}" "combined" "" "${organism}"; then
      # The full validation loop at B=1000 requires ~800h sequentially for E. coli
      # (1,637 retained edges).  Split across CASCADE_SHARD_NUM parallel shard jobs,
      # each validating ~40 edges in ~24h.  A merge job then applies global BH-FDR
      # across all shards, and the main cascade job loads the merged result instead
      # of re-running validation.
      shard_total="${CASCADE_SHARD_NUM}"
      shard_jobs=()
      for shard_idx in $(seq 0 $((shard_total - 1))); do
        if should_submit "${cascade_dep}" shard_ready "combined" "" "${organism}" "${shard_idx}" "${shard_total}"; then
          shard_job="$(
            PARTITION="${CASCADE_PARTITION}"
            submit_job "${organism_prefix}_cval_s${shard_idx}" "${CASCADE_SHARD_TIME}" "${CASCADE_SHARD_MEM}" "${cascade_dep}" \
              "\"\${AMR_CASCADE_PYTHON}\" scripts/run_cascade_validation_shard.py --env ${ENV_NAME} --gold-scope combined --organism '${organism}' --shard-index ${shard_idx} --shard-total ${shard_total}${VALIDATION_OVERWRITE_ARG}"
          )"
          echo "  Cascade shard ${shard_idx}/${shard_total} ${organism}: ${shard_job}"
          submitted_jobs+=("${shard_job}")
          shard_jobs+=("${shard_job}")
        else
          skip_ready "cascade shard ${shard_idx}/${shard_total} ${organism}"
        fi
      done

      shard_dep="$(join_colon "${shard_jobs[@]}")"
      if should_submit "${shard_dep}" validation_merge_ready "combined" "" "${organism}"; then
        merge_job="$(
          PARTITION="${CASCADE_PARTITION}"
          submit_job "${organism_prefix}_cval_merge" "${CASCADE_MERGE_TIME}" "${CASCADE_MERGE_MEM}" "${shard_dep}" \
            "\"\${AMR_CASCADE_PYTHON}\" scripts/merge_cascade_validation_shards.py --env ${ENV_NAME} --gold-scope combined --organism '${organism}' --shard-total ${shard_total}${VALIDATION_OVERWRITE_ARG}"
        )"
        echo "Cascade validation merge ${organism}: ${merge_job}"
        submitted_jobs+=("${merge_job}")
        cascade_dep="${merge_job}"
      else
        skip_ready "cascade validation merge ${organism}"
      fi

      if [[ "${VALIDATION_ONLY}" -eq 0 ]]; then
        combined_cascade_job="$(
          PARTITION="${CASCADE_PARTITION}"
          submit_job "${organism_prefix}_cascade" "${CASCADE_TIME}" "${CASCADE_MEM}" "${cascade_dep}" \
            "\"\${AMR_CASCADE_PYTHON}\" scripts/run_cascade_analysis.py --env ${ENV_NAME} --gold-scope combined --organism '${organism}' ${CASCADE_EXTRA_ARGS}"
        )"
        echo "Combined cascade ${organism}: ${combined_cascade_job}"
        submitted_jobs+=("${combined_cascade_job}")
        cascade_dep="${combined_cascade_job}"
      fi
    else
      skip_ready "combined cascade ${organism}"
    fi
  fi

  prevalence_dep="${cascade_dep}"
  if [[ "${RUN_PREVALENCE}" -eq 1 ]]; then
    if should_submit "${prevalence_dep}" prevalence_ready "combined" "" "${organism}"; then
      prevalence_job="$(
        submit_job "${organism_prefix}_prev" "${PREVALENCE_TIME}" "${PREVALENCE_MEM}" "${prevalence_dep}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_prevalence_analysis.py --env ${ENV_NAME} --scope combined --organism '${organism}' --figure-format html --figure-format png --figure-format svg --figure-format pdf"
      )"
      echo "Prevalence ${organism}: ${prevalence_job}"
      submitted_jobs+=("${prevalence_job}")
      prevalence_dep="${prevalence_job}"
    else
      skip_ready "prevalence ${organism}"
    fi
  fi

  feature_dep="${combined_dep}"
  if [[ "${RUN_FEATURES}" -eq 1 ]]; then
    # Feature matrices include training-site cascade features when
    # modeling.include_cascade_features=true. Depend on site cascade outputs when
    # they are part of this DAG so features cannot train on stale edge reports.
    feature_inputs=("${feature_dep}" "${site_cascade_jobs[@]}" "${comorbidity_jobs[@]}")
    feature_input_deps="$(join_colon "${feature_inputs[@]}")"
    if should_submit "${feature_input_deps}" feature_ready "combined" "" "${organism}"; then
      feature_job="$(
        submit_job "${organism_prefix}_features" "${FEATURE_TIME}" "${FEATURE_MEM}" "${feature_input_deps}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_feature_build.py --env ${ENV_NAME} --scope combined --organism '${organism}'"
      )"
      echo "Features ${organism}: ${feature_job}"
      submitted_jobs+=("${feature_job}")
      feature_dep="${feature_job}"
    else
      skip_ready "features ${organism}"
    fi
  fi

  training_dep=""
  if [[ "${RUN_TRAINING}" -eq 1 ]]; then
    if [[ -n "${THRESHOLD_STRATEGY}" ]] || should_submit "${feature_dep}" training_ready "combined" "" "${organism}"; then
      threshold_arg=""
      [[ -n "${THRESHOLD_STRATEGY}" ]] && threshold_arg=" --threshold-strategy ${THRESHOLD_STRATEGY}"
      training_job="$(
        submit_job "${organism_prefix}_training" "${TRAINING_TIME}" "${TRAINING_MEM}" "${feature_dep}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_training.py --env ${ENV_NAME} --scope combined --organism '${organism}'${threshold_arg}"
      )"
      echo "Training ${organism}: ${training_job}"
      submitted_jobs+=("${training_job}")
      training_dep="${training_job}"
    else
      skip_ready "training ${organism}"
    fi
  fi

  threshold_comparison_dep=""
  if [[ "${RUN_THRESHOLD_COMPARISON}" -eq 1 ]]; then
    if should_submit "${feature_dep}" threshold_comparison_ready "combined" "" "${organism}"; then
      threshold_comparison_job="$(
        submit_job "${organism_prefix}_threshold_compare" "${TRAINING_TIME}" "${TRAINING_MEM}" "${feature_dep}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_threshold_strategy_comparison.py --env ${ENV_NAME} --scope combined --organism '${organism}' --split-strategy site"
      )"
      echo "Threshold comparison ${organism}: ${threshold_comparison_job}"
      submitted_jobs+=("${threshold_comparison_job}")
      threshold_comparison_dep="${threshold_comparison_job}"
    else
      skip_ready "threshold comparison ${organism}"
    fi
  fi

  if [[ "${RUN_REPORTING}" -eq 1 ]]; then
    renderer_check=""
    [[ "${PUBLICATION}" != all ]] && renderer_check="\"\${AMR_CASCADE_PYTHON}\" scripts/check_publication_renderer.py && "
    report_inputs=("${prevalence_dep}" "${site_cascade_jobs[@]}")
    [[ -n "${training_dep}" ]] && report_inputs+=("${training_dep}")
    [[ -n "${threshold_comparison_dep}" ]] && report_inputs+=("${threshold_comparison_dep}")
    report_deps="$(join_colon "${report_inputs[@]}")"
    organism_publication_dep="${report_deps}"
    if should_submit "${report_deps}" reporting_ready "combined" "" "${organism}"; then
      report_job="$(
        submit_job "${organism_prefix}_report" "${REPORT_TIME}" "${REPORT_MEM}" "${report_deps}" \
          "${renderer_check}\"\${AMR_CASCADE_PYTHON}\" scripts/run_reporting.py --env ${ENV_NAME} --scope combined --organism '${organism}' --figure-format html --figure-format png --figure-format svg --figure-format pdf ${REPORT_FIGURE_ARGS} ${REPORT_PRESENTATION_ARGS}"
      )"
      echo "Report ${organism}: ${report_job}"
      submitted_jobs+=("${report_job}")
      organism_publication_dep="${report_job}"
    else
      skip_ready "report ${organism}"
    fi
    if [[ "${RUN_READINESS_AUDIT}" -eq 1 ]]; then
      readiness_args=""
      [[ "${RUN_TRAINING}" -eq 1 || "${RUN_THRESHOLD_COMPARISON}" -eq 1 || "${RUN_ALL_FIGURES}" -eq 1 ]] && readiness_args="--require-training"
      if should_submit "${organism_publication_dep}" publication_readiness_ready "combined" "" "${organism}"; then
        readiness_job="$(
          submit_job "${organism_prefix}_readiness_audit" "${READINESS_AUDIT_TIME}" "${READINESS_AUDIT_MEM}" "${organism_publication_dep}" \
            "\"\${AMR_CASCADE_PYTHON}\" scripts/run_publication_readiness_audit.py --env ${ENV_NAME} --scope combined --organism '${organism}' ${readiness_args}"
        )"
        echo "Publication readiness audit ${organism}: ${readiness_job}"
        submitted_jobs+=("${readiness_job}")
        publication_terminal_jobs+=("${readiness_job}")
      else
        skip_ready "publication readiness audit ${organism}"
      fi
    elif [[ -n "${organism_publication_dep}" ]]; then
      publication_terminal_jobs+=("${organism_publication_dep}")
    fi
  fi
done

if [[ "${RUN_ESKAPE}" -eq 1 ]]; then
  echo
  echo "Submitting ESKAPE-family validation: ${#SITES[@]} site(s) x ${#ESKAPE_TARGETS[@]} target(s) (site scope), plus ${#ESKAPE_TARGETS[@]} target(s) (combined scope)."
  echo "Each (scope, target) pair is an independent job -- no target waits on another."

  eskape_root="${PROJECT_ROOT}/${DATA_ROOT_DIR}/artifacts/eskape_validation/armd"
  eskape_tables_root="${TABLES_ROOT}/eskape"

  for raw_site in "${SITES[@]}"; do
    site="$(trim "${raw_site}")"
    [[ -n "${site}" ]] || continue
    site_slug="$(slugify "${site}")"
    site_target_jobs=()

    for raw_target in "${ESKAPE_TARGETS[@]}"; do
      target="$(trim "${raw_target}")"
      [[ -n "${target}" ]] || continue
      target_slug="$(slugify "${target}")"
      per_target_dir="${eskape_tables_root}/_per_target/site/${site_slug}/${target_slug}"

      if should_submit "${common_dep}" eskape_ready "site" "${site}" "${target}"; then
        eskape_job="$(
          PARTITION="${CASCADE_PARTITION}"
          submit_job "amr_eskape_${site_slug}_${target_slug}" "${ESKAPE_TIME}" "${ESKAPE_MEM}" "${common_dep}" \
            "\"\${AMR_CASCADE_PYTHON}\" scripts/run_eskape_cascade_validation.py --env ${ENV_NAME} --armd-source-scope site --armd-site '${site}' --targets '${target}' --armd-output-root '${eskape_root}' --summary-dir '${per_target_dir}'"
        )"
        echo "ESKAPE ${site} | ${target}: ${eskape_job}"
        submitted_jobs+=("${eskape_job}")
        site_target_jobs+=("${eskape_job}")
      else
        skip_ready "ESKAPE ${site} | ${target}"
      fi
    done

    site_merge_deps="$(join_colon "${site_target_jobs[@]}")"
    if should_submit "${site_merge_deps}" eskape_merge_ready "site" "${site}"; then
      eskape_site_merge_job="$(
        submit_job "amr_eskape_${site_slug}_merge" "00:30:00" "16G" "${site_merge_deps}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/merge_eskape_summaries.py --input-glob '${eskape_tables_root}/_per_target/site/${site_slug}/*/eskape_cascade_comparison.csv' --output-csv '${eskape_tables_root}/site_${site}/eskape_cascade_comparison.csv' --output-json '${eskape_tables_root}/site_${site}/eskape_cascade_comparison.json'"
      )"
      echo "ESKAPE merge ${site}: ${eskape_site_merge_job}"
      submitted_jobs+=("${eskape_site_merge_job}")
      publication_terminal_jobs+=("${eskape_site_merge_job}")
    else
      skip_ready "ESKAPE merge ${site}"
    fi
  done

  combined_target_jobs=()
  for raw_target in "${ESKAPE_TARGETS[@]}"; do
    target="$(trim "${raw_target}")"
    [[ -n "${target}" ]] || continue
    target_slug="$(slugify "${target}")"
    per_target_dir="${eskape_tables_root}/_per_target/combined/${target_slug}"

    if should_submit "${common_dep}" eskape_ready "combined" "" "${target}"; then
      eskape_job="$(
        PARTITION="${CASCADE_PARTITION}"
        submit_job "amr_eskape_combined_${target_slug}" "${ESKAPE_TIME}" "${ESKAPE_MEM}" "${common_dep}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_eskape_cascade_validation.py --env ${ENV_NAME} --armd-source-scope combined --targets '${target}' --armd-output-root '${eskape_root}' --summary-dir '${per_target_dir}'"
      )"
      echo "ESKAPE combined | ${target}: ${eskape_job}"
      submitted_jobs+=("${eskape_job}")
      combined_target_jobs+=("${eskape_job}")
    else
      skip_ready "ESKAPE combined | ${target}"
    fi
  done

  combined_merge_deps="$(join_colon "${combined_target_jobs[@]}")"
  if should_submit "${combined_merge_deps}" eskape_merge_ready "combined"; then
    eskape_combined_merge_job="$(
      submit_job "amr_eskape_combined_merge" "00:30:00" "16G" "${combined_merge_deps}" \
        "\"\${AMR_CASCADE_PYTHON}\" scripts/merge_eskape_summaries.py --input-glob '${eskape_tables_root}/_per_target/combined/*/eskape_cascade_comparison.csv' --output-csv '${eskape_tables_root}/combined_armd/eskape_cascade_comparison.csv' --output-json '${eskape_tables_root}/combined_armd/eskape_cascade_comparison.json'"
    )"
    echo "ESKAPE merge combined: ${eskape_combined_merge_job}"
    submitted_jobs+=("${eskape_combined_merge_job}")
    publication_terminal_jobs+=("${eskape_combined_merge_job}")
  else
    skip_ready "ESKAPE merge combined"
  fi
fi

if [[ "${RUN_AUDIT}" -eq 1 ]]; then
  audit_deps="$(join_colon "${publication_terminal_jobs[@]}")"
  for organism in "${ORGANISMS[@]}"; do
    organism_slug="$(slugify "${organism}")"
    if should_submit "${audit_deps}" scientific_audit_ready "combined" "" "${organism}"; then
      audit_job="$(
        submit_job "amr_scientific_audit_${organism_slug}" "${AUDIT_TIME}" "${AUDIT_MEM}" "${audit_deps}" \
          "\"\${AMR_CASCADE_PYTHON}\" scripts/run_scientific_audit.py --env ${ENV_NAME} --scope combined --organism '${organism}'"
      )"
      echo "Scientific audit | ${organism}: ${audit_job}"
      submitted_jobs+=("${audit_job}")
    else
      skip_ready "scientific audit | ${organism}"
    fi
  done
fi

if [[ "${#submitted_jobs[@]}" -gt 0 ]]; then
  echo
  echo "Submitted ${#submitted_jobs[@]} job(s)."
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    # Persist the job ID list so the user can re-attach with --status later.
    job_file="${LOG_DIR}/pipeline_$(date '+%Y%m%d_%H%M%S').jobs"
    {
      printf '# AMR Cascade Platform pipeline submission\n'
      printf '# Submitted: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')"
      printf '# Sites: %s\n' "${SITES[*]}"
      printf '# Organisms: %s\n' "${ORGANISMS[*]}"
      printf '%s\n' "${submitted_jobs[@]}"
    } > "${job_file}"
    echo "Job IDs saved to: ${job_file}"
    echo
    echo "Track live status:"
    job_csv="$(IFS=,; printf '%s' "${submitted_jobs[*]}")"
    echo "  squeue -j ${job_csv}"
    echo "Re-attach to status anytime:"
    echo "  bash $(basename "${BASH_SOURCE[0]}") --status ${job_file}"
  fi
else
  echo
  echo "No jobs submitted; all enabled stages are already complete."
fi

# Optional blocking wait + final state report.
if [[ "${WAIT_FOR_JOBS}" -eq 1 && "${DRY_RUN}" -eq 0 && "${#submitted_jobs[@]}" -gt 0 ]]; then
  wait_for_jobs "${submitted_jobs[@]}"
  if report_final_states "${submitted_jobs[@]}"; then
    exit 0
  else
    exit 1
  fi
fi
