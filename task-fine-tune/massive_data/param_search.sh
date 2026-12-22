#!/usr/bin/env bash
set -euo pipefail

TOKENIZER=('unigram' 'superbpe')

EPOCHS=30

vocab=${1:?Usage: $0 <vocab> [lang1 lang2 ...]}
shift
if [[ $# -gt 0 ]]; then
  languages=("$@")
else
  #languages=('fi' 'pl' 'ko' 'ru' 'zh' 'fr' 'tr') 
  languages=('en')
fi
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
            run_id="${language}_lr${lr}_bs${batch_size}_${STRATEGY}_${tokenizer}"
            log_file="logs/runs/${run_id}.log"

            echo "Running ${run_id}"

            python -u model_train.py "$language" \
                --model_name "$MODEL_NAME" \
                --epoch "$EPOCHS" \
                --batch_size "$batch_size" \
                --learning_rate "$lr" \
                --fine_tuning_strategy "$STRATEGY" \
                2>&1 | tee "$log_file"
              done
          done
        done
    done
done
