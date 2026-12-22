#!/usr/bin/env bash

set -euo pipefail

LANGUAGES=("ar")
TOKENIZERS=("unigram")
EPOCHS=30
vocab=65536
STRATEGIES=("full")
LEARNING_RATES=("1e-5" "2e-5" "5e-5")
BATCH_SIZES=(8 16 32)

EXPERIMENTS=('parallel3')
mkdir -p logs/scale

for language in "${LANGUAGES[@]}"; do
    for tokenizer in "${TOKENIZERS[@]}"; do
        for lr in "${LEARNING_RATES[@]}"; do
            for strategy in "${STRATEGIES[@]}"; do
                for batch_size in "${BATCH_SIZES[@]}"; do
                  for exp in "${EXPERIMENTS[@]}"; do

                    MODEL_NAME="parallelm/gpt2_small_${language^^}_${tokenizer}_${vocab}_${exp}_42"
                    run_id="${language}_lr${lr}_bs${batch_size}_${strategy}_${tokenizer}"
                    log_file="logs/scale/${run_id}.log"

                    echo "Running ${run_id}"

                    python -u model_train.py "$language" \
                        --model_name "$MODEL_NAME" \
                        --epoch "$EPOCHS" \
                        --batch_size "$batch_size" \
                        --learning_rate "$lr" \
                        --fine_tuning_strategy "$strategy" \
                        2>&1 | tee "$log_file"
                  done
                done
            done
        done
    done
done
