#!/bin/bash
#SBATCH --job-name=crossword
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=3-00:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=16

# CPU ONLY: no GPU is requested. On CPU the model loads in float32 (an 8B model needs
# ~33 GB of RAM, hence --mem=48G) and generates ~0.5-2 tokens/s, so expect
# ~5-20 min per puzzle for our method, more with ablations. ToT is too slow for CPU.
# To use a GPU instead: add the line  #SBATCH --gres=gpu:1  and lower --mem to 32G.

# Run crossword experiments on SLURM. Submit FROM THE REPO ROOT (logs/ must exist):
#
#   mkdir -p logs
#   sbatch scripts/run.sbatch                                   # quick check: 3 dev puzzles, our method
#   sbatch scripts/run.sbatch --split dev --n 20 --methods astar ablations
#   sbatch scripts/run.sbatch --split test --methods astar ablations
#   (ToT: add "tot" only on a GPU, or on CPU with few puzzles, e.g. --n 2 --tot-time-limit 20)
#
# Anything after the script name is passed to scripts/run.py (see its --help).
# Another model:  MODEL=../models/Gemma4-E4B sbatch scripts/run.sbatch --split dev --n 20
# Watch a job:    squeue -u $USER ;  tail -f logs/crossword_<jobid>.out
#
# Results append to results/*.jsonl as each puzzle finishes, and LLM answers are cached,
# so if the job hits the time limit, just submit the same command again: it resumes.

set -euo pipefail

MODEL="${MODEL:-../models/Qwen3-8B}"
if [ "$#" -eq 0 ]; then
    set -- --split dev --n 3 --methods astar       # default: quick check
fi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source .venv/bin/activate

# the weights are local: don't let transformers try to reach the Hugging Face hub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-?} | memory: ${SLURM_MEM_PER_NODE:-?} MB | GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
echo "model: $MODEL"
echo "args:  $*"
echo

python -u scripts/run.py --model "$MODEL" "$@"

echo
echo "Job finished at $(date)"
