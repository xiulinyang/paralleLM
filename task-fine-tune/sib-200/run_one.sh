#!/usr/bin/env bash

set -euo pipefail

LANGUAGES=("en" "fr" "ru" "zh" "ko" "ar" "tr" "de" "pl")
TOKENIZERS=("unigram")
EPOCHS=30
STRATEGIES=("linear")
LEARNING_RATES=("5e-4" "5e-3")
BATCH_SIZES=(8 4)

mkdir -p logs/runs

for language in "${LANGUAGES[@]}"; do
    for tokenizer in "${TOKENIZERS[@]}"; do
        for lr in "${LEARNING_RATES[@]}"; do
            for strategy in "${STRATEGIES[@]}"; do
                for batch_size in "${BATCH_SIZES[@]}"; do

                    MODEL_NAME="parallelm/gpt2_small_${language^^}_${tokenizer}_65536_parallel10_42"
                    run_id="${language}_lr${lr}_bs${batch_size}_${strategy}_${tokenizer}"
                    log_file="logs/runs/${run_id}.log"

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
