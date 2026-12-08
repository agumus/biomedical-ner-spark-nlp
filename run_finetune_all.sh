#!/bin/zsh
# The five fine-tuning runs of BioBERT, one after the other (seeds 7, 17, 27, 37, 47).
# About 16 minutes a run on an M5 Max, about 80 minutes in all.
# Start it from the repository folder, in the environment "hfner":
#     conda activate hfner
#     ./run_finetune_all.sh
# Notebook 03 does the same from its cells; this script is for a terminal.
#
# It can be stopped and started again: a finished seed is never run again or changed (see finetune_ner.py).
# A run that is stopped before its end starts from the beginning the next time.
# The script keeps the Mac awake while a run works. Keep the charger in and the lid open.
#
# Fixed on 7 Dec 2026, before any of these runs: the model, the settings and the five seeds (finetune_ner.py).
# All five runs are reported; where one number has to stand for the fine-tuned model, it is seed 7.
# The epoch is chosen on the development file. The test file is tagged once per run, at the end.
set -e

python -c "import torch, transformers" 2>/dev/null || { echo "Activate the environment first: conda activate hfner"; exit 1; }

for seed in 7 17 27 37 47; do
    python -u finetune_ner.py --seed $seed
done
