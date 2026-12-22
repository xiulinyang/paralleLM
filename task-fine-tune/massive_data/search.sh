#!/usr/bin/env bash

set -euo pipefail

if (($# == 0)); then
    echo "Usage: $0 <language1> [language2 ...]"
    exit 1
fi

LANGUAGES=("$@")

TOKENIZERS=("unigram")
STRATEGIES=("partial" "full")

EPOCHS=30
DATA_ROOT="massive_data"
LOG_ROOT="logs/runs"

mkdir -p "$LOG_ROOT"


run_one_experiment() {
    local language="$1"
    local tokenizer="$2"
    local strategy="$3"
    local learning_rate="$4"
    local batch_size="$5"

    local model_name
    local run_id
    local log_file

    model_name="parallelm/gpt2_small_${language^^}_${tokenizer}_65536_parallel10_42"

    run_id="${language}_lr${learning_rate}_bs${batch_size}_${strategy}_${tokenizer}"
    log_file="${LOG_ROOT}/${run_id}.log"

    echo
    echo "Running additional experiment: ${run_id}"

    python -u model_train.py "$language" \
        --model_name "$model_name" \
        --epoch "$EPOCHS" \
        --batch_size "$batch_size" \
        --learning_rate "$learning_rate" \
        --fine_tuning_strategy "$strategy" \
        2>&1 | tee "$log_file"
}


BOUNDARY_FILE="${LOG_ROOT}/boundary_candidates_unigram.tsv"

candidate_line_count=$(wc -l < "$BOUNDARY_FILE")

if ((candidate_line_count <= 1)); then
    echo "No boundary optimum found."
    exit 0
fi



while IFS=$'\t' read -r \
    language \
    tokenizer \
    strategy \
    learning_rate \
    batch_size
do
    language="${language,,}"
    run_one_experiment \
        "$language" \
        "$tokenizer" \
        "$strategy" \
        "$learning_rate" \
        "$batch_size"

done < <(
    tail -n +2 "$BOUNDARY_FILE"
)


echo
echo "Additional boundary search completed."
echo "Candidates were read from: $BOUNDARY_FILE"
