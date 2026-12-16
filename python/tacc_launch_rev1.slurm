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
# Lustre and pylauncher's scratch files stay off $WORK. Each task writes its
# result straight to results_rev1/ on $WORK when it finishes, and its output
# to logs/rev1_tasks_<jobid>/<problem>_<arm>_ninit<n>_rep<N>.log.
# Pack the env once (login node), and again after any change to it:
#   conda activate bo-botorch
#   mkdir -p $WORK/local/envpacks && tar -C $CONDA_PREFIX -cf $WORK/local/envpacks/bo-botorch.tar .
# Other command file (e.g. the pilot):
#   sbatch --export=ALL,CMDFILE=tacc_rev1_pilot.txt -t 01:30:00 tacc_launch_rev1.slurm
# Matched-pairs batch (BoTorch arms, results to results_rev1_pairs/):
#   sbatch --export=ALL,CMDFILE=tacc_rev1_pairs_commands.txt,OUTDIR=results_rev1_pairs -t 03:00:00 tacc_launch_rev1.slurm
# Round 3 (each command carries its own --outdir; do not set OUTDIR):
#   sbatch --export=ALL,CMDFILE=tacc_rev1_round3_a.txt,FINALIZE=a -t 24:00:00 tacc_launch_rev1.slurm
#   sbatch --export=ALL,CMDFILE=tacc_rev1_round3_b.txt,FINALIZE=b -t 24:00:00 tacc_launch_rev1.slurm
# FINALIZE=a|b: when every job of the batch has its result, run the batch's
# analysis and commit + push its results and reports (tacc_finalize_rev1.sh).
# Omit it to only run the jobs.
# Rerun of batch B's missing runs, split over 8 single-node jobs (the env is
# staged on the first node's /tmp, so one job = one node); each finalize checks
# the full batch list, so the last job to finish commits and pushes:
#   for i in 0 1 2 3 4 5 6 7; do sbatch --export=ALL,CMDFILE=tacc_rev1_round3_b_missing_p$i.txt,FINALIZE=b,FINALIZE_CMDFILE=tacc_rev1_round3_b.txt,CORES_PER_TASK=8 -t 48:00:00 tacc_launch_rev1.slurm; done

CMDFILE=${CMDFILE:-tacc_rev1_commands.txt}
ENVTAR=${ENVTAR:-$WORK/local/envpacks/bo-botorch.tar}
OUTDIR=${OUTDIR:-}   # optional: override every command's --outdir
FINALIZE=${FINALIZE:-}   # optional: a|b, analyse + commit + push when complete
FINALIZE_CMDFILE=${FINALIZE_CMDFILE:-$CMDFILE}   # full batch list finalize checks
# Cores reserved per task: 128/CORES_PER_TASK tasks run at once. Use 8 (16 at
# once) for the 1,000-evaluation batch B: 128 at once ran out of memory, and
# 32 at once was on track to (memory still rising after 15 min).
CORES_PER_TASK=${CORES_PER_TASK:-1}

# Under sbatch, $0 is Slurm's spooled copy of this script; run from the submit dir.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
SRC=$PWD
[ -f "$CMDFILE" ] && [ -f "$ENVTAR" ] || { echo "missing $CMDFILE or $ENVTAR"; exit 1; }

# Provenance from the repo on $WORK (the /tmp copy is not a git repository)
DIRTY=$(git --no-optional-locks status --porcelain --untracked-files=no -- .)
export BO_GIT_COMMIT="$(git rev-parse HEAD)${DIRTY:+-dirty}"
echo "commit $BO_GIT_COMMIT  cmdfile $CMDFILE  $(wc -l < "$CMDFILE") jobs"

RUN=/tmp/bo_rev1_$SLURM_JOB_ID
TASKLOGS=$SRC/logs/rev1_tasks_$SLURM_JOB_ID
mkdir -p "$RUN/env" "$TASKLOGS"
trap 'rm -rf "$RUN"' EXIT
tar -xf "$ENVTAR" -C "$RUN/env"
cp ./*.py "$RUN/"
# Point each command's --outdir at the same folder on $WORK (or at $OUTDIR if
# set); finished jobs are skipped. Each task logs to its own file, named by
# output folder, problem, arm, n_init and rep.
awk -v src="$SRC" -v over="$OUTDIR" -v logs="$TASKLOGS" '
    { match($0, /--outdir [^ ]+/); od = substr($0, RSTART + 9, RLENGTH - 9)
      if (over != "") od = over
      sub(/--outdir [^ ]+/, "--outdir " src "/" od)
      tag = od; gsub("/", "_", tag)
      print $0 " > " logs "/" tag "_" $5 "_" $7 "_ninit" $11 "_rep" $9 ".log 2>&1" }'     "$CMDFILE" > "$RUN/$CMDFILE"

cd "$RUN"
export PATH="$RUN/env/bin:$PATH"

# One thread per job: 128 single-threaded jobs per node
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

module load pylauncher
python -c "import pylauncher; pylauncher.ClassicLauncher('$CMDFILE', cores=$CORES_PER_TASK)"
for d in $(grep -o -- '--outdir [^ ]*' "$RUN/$CMDFILE" | awk '{print $2}' | sort -u); do
    echo "$(ls "$d"/*.pkl 2>/dev/null | wc -l) result files in $d"
done

if [ -n "$FINALIZE" ]; then
    cd "$SRC"
    unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS
    bash ./tacc_finalize_rev1.sh "$FINALIZE" "$FINALIZE_CMDFILE"
fi
