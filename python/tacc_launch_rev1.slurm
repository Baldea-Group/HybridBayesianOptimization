#!/bin/bash
#SBATCH -J bo_rev1
#SBATCH -o logs/bo_rev1_%j.out
#SBATCH -e logs/bo_rev1_%j.err
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 04:00:00
#SBATCH -A DDM25011
#SBATCH --mail-type=ALL
#SBATCH --mail-user=joshua.hammond@utexas.edu

# AIChE J. revision-1 runs (run_rev1_job.py). Generate the command file first:
#   python tacc_generate_rev1_commands.py     (also creates logs/)
# Estimated ~55-75 core-h for the default 780 jobs -> ~1-1.5 h on one node.
#
# The jobs run from node-local /tmp: the code and a packed copy of the conda
# env are staged there, so 128 concurrent Python processes do not import from
# Lustre and pylauncher's per-task files stay off $WORK. Finished results are
# copied back to results_rev1/ every 10 min and at exit; pylauncher's task
# logs come back as logs/pylauncher_<jobid>.tgz.
# Pack the env once (login node), and again after any change to it:
#   conda activate bo-botorch
#   mkdir -p $WORK/local/envpacks && tar -C $CONDA_PREFIX -cf $WORK/local/envpacks/bo-botorch.tar .
# Other command file (e.g. the pilot):
#   sbatch --export=ALL,CMDFILE=tacc_rev1_pilot.txt -t 01:30:00 tacc_launch_rev1.slurm

CMDFILE=${CMDFILE:-tacc_rev1_commands.txt}
ENVTAR=${ENVTAR:-$WORK/local/envpacks/bo-botorch.tar}

# Under sbatch, $0 is Slurm's spooled copy of this script; run from the submit dir.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
SRC=$PWD
[ -f "$CMDFILE" ] && [ -f "$ENVTAR" ] || { echo "missing $CMDFILE or $ENVTAR"; exit 1; }

# Provenance from the repo on $WORK (the /tmp copy is not a git repository)
DIRTY=$(git --no-optional-locks status --porcelain --untracked-files=no -- .)
export BO_GIT_COMMIT="$(git rev-parse HEAD)${DIRTY:+-dirty}"
echo "commit $BO_GIT_COMMIT  cmdfile $CMDFILE  $(wc -l < "$CMDFILE") jobs"

RUN=/tmp/bo_rev1_$SLURM_JOB_ID
mkdir -p "$RUN/env" "$RUN/results_rev1" "$SRC/results_rev1"
tar -xf "$ENVTAR" -C "$RUN/env"
cp ./*.py "$CMDFILE" "$RUN/"
cp results_rev1/*.pkl "$RUN/results_rev1/" 2>/dev/null   # finished jobs are skipped

sync_back() { cp -u "$RUN"/results_rev1/*.pkl "$SRC/results_rev1/" 2>/dev/null; }
finish() {
    [ -d "$RUN" ] || return 0
    sync_back
    tar -C "$RUN" -czf "$SRC/logs/pylauncher_$SLURM_JOB_ID.tgz" "pylauncher_tmp$SLURM_JOB_ID" 2>/dev/null
    rm -rf "$RUN"
}
trap finish EXIT
trap 'finish; exit 1' TERM
( while sleep 600; do sync_back; done ) &

cd "$RUN"
export PATH="$RUN/env/bin:$PATH"

# One thread per job: 128 single-threaded jobs per node
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

module load pylauncher
python -c "import pylauncher; pylauncher.ClassicLauncher('$CMDFILE', cores=1)"
echo "$(ls "$RUN"/results_rev1/*.pkl 2>/dev/null | wc -l) result files in /tmp at end"
