# CORGI on Slurm - edit the paths below for your cluster. Every hpc/ script sources it.
# (The defaults are the author's paths on NC State's Hazel cluster.)

# Where the conda environment lives. Environments are several GB: put it in
# project/app space, not a small home directory.
export CORGI_ENV="${CORGI_ENV:-/usr/local/usrapps/maize/ntanduk/corgi_env}"
# Source clones for dynGENIE3 and SWING (time-series methods), and Apptainer images.
export CORGI_EXT="${CORGI_EXT:-/usr/local/usrapps/maize/ntanduk/corgi_ext}"
export CORGI_SIF_DIR="${CORGI_SIF_DIR:-/share/maize/ntanduk/corgi_sif}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$CORGI_SIF_DIR/cache}"

# Data and output (relative to the repository root unless absolute)
export BENCH="${BENCH:-benchmarks}"
export RESULTS="${RESULTS:-results}"

# Slurm. Leave PARTITION/ACCOUNT/QOS empty to use your defaults.
export PARTITION="${PARTITION:-}"
export ACCOUNT="${ACCOUNT:-}"
export QOS="${QOS:-}"
export ALG_CPUS=8                 # per algorithm job
export FAST_TIME=1-00:00:00       # most algorithms: minutes on DREAM4, hours on DREAM5
export FAST_MEM=32G
export SLOW_TIME=4-00:00:00       # TIGRESS, BNLEARN, GLASSO, PIDC...: some may not
export SLOW_MEM=64G               # finish on 6,000 genes; whatever finishes is used
export GCN_TIME=1-00:00:00        # R-GCN per dataset (reconstruct.sbatch)
export GCN_MEM=96G
export GCN_CPUS=16
export COMBINE_TIME=$GCN_TIME COMBINE_MEM=$GCN_MEM COMBINE_CPUS=$GCN_CPUS   # older scripts
export MAX_PARALLEL=40            # tasks of one array running at once

# One job per dataset (run_dataset.sbatch): one node runs every algorithm,
# PARALLEL_ALGS at a time, each with (node CPUs / PARALLEL_ALGS) threads.
export PARALLEL_ALGS="${PARALLEL_ALGS:-4}"
# R-GCN: independent trainings averaged (package default 3; 10 is steadier:
# AUPR spread across seed sets 0.007 vs 0.011 on DREAM4 multifactorial).
export GCN_ITERATIONS="${GCN_ITERATIONS:-10}"
export CORGI_COMBINE_ARGS="${CORGI_COMBINE_ARGS:---iterations $GCN_ITERATIONS}"   # submit.sh path
export ALG_TIMEOUT="${ALG_TIMEOUT:-54h}"   # per algorithm; leaves ~18 h of a 3-day job
                                           # for the combine. Unfinished ones are skipped.

# Container algorithms (--containers) run with Apptainer.
export APPTAINER_MODULE="${APPTAINER_MODULE:-apptainer/1.4.2-1}"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$CORGI_SIF_DIR/tmp}"

export DYNGENIE3_PATH="${DYNGENIE3_PATH:-$CORGI_EXT/dynGENIE3/dynGENIE3_python}"
export SWING_PATH="${SWING_PATH:-$CORGI_EXT/SWING}"

load_conda() {
  if command -v conda >/dev/null 2>&1; then CONDA_CMD=conda; return; fi
  for m in conda miniforge3 miniforge miniconda3 miniconda anaconda3 anaconda; do
    module load "$m" >/dev/null 2>&1 && command -v conda >/dev/null 2>&1 && { CONDA_CMD=conda; return; }
  done
  if command -v micromamba >/dev/null 2>&1; then CONDA_CMD=micromamba; return; fi
  echo "No conda/micromamba found. Load your cluster's conda module first." >&2; return 1
}

activate_env() {
  [ -n "$APPTAINER_MODULE" ] && { module load "$APPTAINER_MODULE" >/dev/null 2>&1 || true; }
  [ -n "${CORGI_NO_ACTIVATE:-}" ] && return 0     # environment already active
  load_conda || return 1
  if [ "$CONDA_CMD" = conda ]; then eval "$(conda shell.bash hook)"; conda activate "$CORGI_ENV"
  else eval "$(micromamba shell hook -s bash)"; micromamba activate "$CORGI_ENV"; fi
}

sbatch_common() {   # extra sbatch flags from the settings above
  local f=()
  [ -n "$PARTITION" ] && f+=(--partition="$PARTITION")
  [ -n "$ACCOUNT" ] && f+=(--account="$ACCOUNT")
  [ -n "$QOS" ] && f+=(--qos="$QOS")
  echo "${f[@]}"
}
