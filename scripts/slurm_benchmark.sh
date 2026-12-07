#!/usr/bin/env bash
#SBATCH --job-name=graphpulse-benchmark
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=graphpulse_bench_%j.log
#SBATCH --error=graphpulse_bench_%j.err

set -euo pipefail

echo "GraphPulse SLURM Benchmark | Job: $SLURM_JOB_ID | Tasks: $SLURM_NTASKS"
make all
python3 benchmarks/run_benchmarks.py --procs 1 2 4 8
python3 benchmarks/plot_results.py
