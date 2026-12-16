#!/bin/bash
# Analyse, commit and push one round-3 batch once all of its jobs have results.
# Called at the end of tacc_launch_rev1.slurm when FINALIZE is set:
#   sbatch --export=ALL,CMDFILE=tacc_rev1_round3_a.txt,FINALIZE=a -t 24:00:00 tacc_launch_rev1.slurm
# Run by hand (from python/, in the bo-botorch env, on a compute node):
#   bash tacc_finalize_rev1.sh a tacc_rev1_round3_a.txt
# DRYRUN=1 only reports how many results are missing.
#
# Commits nothing if any result file of the batch is missing (time-out or a
# traceback): resubmit the same sbatch line and the next run finalizes.
# Only the listed result folders and reports are added; logs/ never is.
set -u
BATCH=${1:?usage: tacc_finalize_rev1.sh a|b CMDFILE}
CMDFILE=${2:?usage: tacc_finalize_rev1.sh a|b CMDFILE}
BRANCH=AIChE-rev-1
cd "$(dirname "$(readlink -f "$0")")"

case $BATCH in
  a) ANALYSES="rev1/evaluate_rev1.py rev1/profiles.py rev1/round3_analysis.py"
     PATHS="results_rev1_pairs results_rev1_pairs_nf8 results_rev1_scaling results_rev1_scaling_nf8
            results_rev1_acqopt rev1/rev1_results.md rev1/profiles.md rev1/round3.md rev1/figures"
     MSG="Add revision-1 round-3 results, batch A (noise floor, 20 seeds, scaling, acquisition effort)" ;;
  b) ANALYSES="rev1/round3_analysis.py"
     PATHS="results_rev1_long results_rev1_long_nf8 rev1/round3.md rev1/figures"
     MSG="Add revision-1 round-3 results, batch B (long budget, 1,000 evaluations)" ;;
  *) echo "finalize: unknown batch '$BATCH'"; exit 1 ;;
esac

# 1. Every command must have its result: <outdir>/<problem>_<arm>_ninit<n>_it<rep>.pkl
TOTAL=$(wc -l < "$CMDFILE")
MISSING=$(awk '{ match($0, /--outdir [^ ]+/); od = substr($0, RSTART + 9, RLENGTH - 9)
                 print od "/" $5 "_" $7 "_ninit" $11 "_it" $9 ".pkl" }' "$CMDFILE" |
          while read -r f; do [ -f "$f" ] || echo "$f"; done)
NMISS=$(printf '%s' "$MISSING" | grep -c .)
echo "finalize $BATCH: $((TOTAL - NMISS))/$TOTAL results present"
if [ "$NMISS" -gt 0 ]; then
    printf '%s\n' "$MISSING" | head -5
    echo "finalize $BATCH: $NMISS missing -- not committing; resubmit the same sbatch line"
    exit 0
fi
[ "${DRYRUN:-0}" = 1 ] && { echo "finalize $BATCH: DRYRUN, stopping"; exit 0; }

# 2. One finalize at a time (batch A and B share rev1/round3.md and rev1/figures).
#    mkdir is atomic on Lustre; a lock older than 4 h is left over from a killed job.
LOCK=logs/finalize.lock
for _ in $(seq 360); do
    mkdir "$LOCK" 2>/dev/null && break
    [ -n "$(find "$LOCK" -maxdepth 0 -mmin +240 2>/dev/null)" ] && rm -rf "$LOCK"
    sleep 20
done
[ -d "$LOCK" ] || { echo "finalize $BATCH: could not take $LOCK"; exit 1; }
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

# 3. Analysis
for a in $ANALYSES; do
    echo "finalize $BATCH: python $a"
    python -W ignore "$a" || { echo "finalize $BATCH: $a failed -- not committing"; exit 1; }
done

# 4. Commit and push
git add -- $PATHS || exit 1
if git diff --cached --quiet; then echo "finalize $BATCH: nothing new to commit"; exit 0; fi
git commit -q -m "$MSG" || exit 1
echo "finalize $BATCH: committed $(git rev-parse --short HEAD)"
for try in 1 2 3; do
    if git push origin "$BRANCH"; then echo "finalize $BATCH: pushed to $BRANCH"; break; fi
    echo "finalize $BATCH: push rejected (try $try), rebasing on origin/$BRANCH"
    git pull --rebase --autostash origin "$BRANCH" || {
        git rebase --abort 2>/dev/null
        echo "finalize $BATCH: rebase failed -- commit left local, push by hand"; exit 1; }
    [ $try = 3 ] && echo "finalize $BATCH: push failed 3 times -- commit left local, push by hand"
done
grep -m3 -i 'summary\|headline' rev1/profiles.md rev1/round3.md 2>/dev/null || true
