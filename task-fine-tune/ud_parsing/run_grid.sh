#!/usr/bin/env bash
set -uo pipefail
vocab=$1
fold=$2
EPOCHS=30
seed=42
languages=(en)
TOKENIZER=(superbpe)
LEARNING_RATES=(2e-5 5e-5 1e-4)
BATCH_SIZES=(8 16 32)
EXPERIMENTS=('parallel10')
SIZES=('small')


mkdir -p logs/runs
for language in "${languages[@]}"; do
  for tokenizer in "${TOKENIZER[@]}"; do
     for experiment in "${EXPERIMENTS[@]}"; do
      for size in "${SIZES[@]}"; do
    MODEL_NAME="parallelm/gpt2_${size}_${language^^}_${tokenizer}_${vocab}_${experiment}_42"
    for lr in "${LEARNING_RATES[@]}"; do
      for batch_size in "${BATCH_SIZES[@]}"; do
        run_id="${language}_${MODEL_NAME##*/}_lr${lr}_bs${batch_size}_fold${fold}_s${seed}"
       echo ${run_id}
       	python -u model_train.py "$language" \
            --folder "$fold" --model_name "$MODEL_NAME" --epochs "$EPOCHS" \
            --batch_size "$batch_size" --lr "$lr" --seed "$seed" \
            > "logs/runs/${run_id}.log" 2>&1 \
          || echo "FAILED ${run_id}" >> logs/runs/failed.txt

          done
          done
      done
    done
  done
done
