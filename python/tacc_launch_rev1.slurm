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

# Under sbatch, $0 is Slurm's spooled copy of this script; run from the submit dir.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

eval "$(conda shell.bash hook)"
conda activate bo-botorch   # bo + torch/botorch; see requirements-botorch.txt

# One thread per job: 128 single-threaded jobs per node
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

module load pylauncher
python -c "import pylauncher; pylauncher.ClassicLauncher('tacc_rev1_commands.txt', cores=1)"
