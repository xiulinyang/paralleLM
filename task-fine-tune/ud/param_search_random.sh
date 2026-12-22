#!/usr/bin/env bash
set -euo pipefail

TOKENIZER=('bpe' 'bpe' 'superbpe')

EPOCHS=30
languages=('zh' 'en' 'de' 'fr' 'zh' 'ar' 'tr' 'ko' 'ru' 'fi' 'pl')
vocab=$1
seed=42
STRATEGIES=('full')
LEARNING_RATES=("1e-5" "2e-5" "5e-5")
BATCH_SIZES=(8 16 32)

mkdir -p logs/runs
for language in "${languages[@]}"; do
for tokenizer in "${TOKENIZER[@]}"; do
    for lr in "${LEARNING_RATES[@]}"; do
      for STRATEGY in "${STRATEGIES[@]}"; do
        for batch_size in "${BATCH_SIZES[@]}"; do
            MODEL_NAME="parallelm/gpt2_small_${language^^}_${tokenizer}_${vocab}_parallel10_42"
            run_id="${language}_lr${lr}_bs${batch_size}_${STRATEGY}_${tokenizer}_${vocab}"
            log_file="logs/runs/${run_id}.log"

            echo "Running ${run_id}"

            python -u model_train.py "$language" \
                --model_name "$MODEL_NAME" \
                --epochs "$EPOCHS" \
                --batch_size "$batch_size" \
                --lr "$lr" \
		--random_init \
                --strategy "$STRATEGY" \
                --seed "$seed" \
                2>&1 | tee "$log_file"
              done
          done
        done
    done
done
