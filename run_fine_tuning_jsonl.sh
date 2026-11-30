#!/bin/bash
#SBATCH --account=das
#SBATCH --partition=das-prio,das
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=lars.zandbergen@ru.nl
#SBATCH --qos=das-small
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --exclude=cn104
#SBATCH --time=4:00:00
#SBATCH --signal=USR2@300
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/fine-tuning-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/fine-tuning-%j.err

# Usage: sbatch run_fine_tuning_jsonl.sh <oa-mine|ae-110k> [extra fine-tuning_jsonl.py arguments]
# Test:  sbatch --time=30 run_fine_tuning_jsonl.sh oa-mine --subset_size 32 --epochs 1 --logging_steps 4

set -e
PROJECT=/vol/csedu-nobackup/project/lzandbergen
dataset=${1:?Usage: sbatch run_fine_tuning_jsonl.sh <oa-mine|ae-110k> [arguments]}
shift

cd "$PROJECT/lars-zandbergen-pdf-extraction-main"
source "$PROJECT/.venv/bin/activate"
echo "Node: $(hostname)"

# srun makes sure the Python process receives the signal sent before the time limit
srun python -u fine-tuning_jsonl.py \
    --data_path "$PROJECT/ExtractGPT/data/processed_datasets_gpt3_5_ft/${dataset}/ft_multiple_attribute_values-${dataset}.jsonl" \
    "$@"
