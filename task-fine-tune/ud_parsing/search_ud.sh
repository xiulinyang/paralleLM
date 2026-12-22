#!/usr/bin/env bash

set -euo pipefail

DATA_ROOT="."
EPOCHS=30
languages=('en' 'zh' 'ar')
vocabs=(65536 32768)
experiments=('parallel3-100' 'parallel3')
sizes=('medium' 'small')
STRATEGIES=('full')
SEED=42
TOKENIZERS=("superbpe")
mkdir -p logs/runs


run_one_experiment() {
    local language="$1"
    local tokenizer="$2"
    local strategy="$3"
    local learning_rate="$4"
    local batch_size="$5"
    local vocab_size="$6"
    local size="$7"
    local experiment="$8"
    local model_name
    local run_id
    local log_file
    model_name="parallelm/gpt2_${size}_${language^^}_${tokenizer}_${vocab_size}_${experiment}_42"

    run_id="${language}_lr${learning_rate}_bs${batch_size}_${strategy}_${tokenizer}_gpt2_${size}_${language^^}_${tokenizer}_${vocab_size}_${experiment}_42"
    echo
    echo "Running additional experiment: ${run_id}"
    log_file="logs/runs/${run_id}.log"
     python -u model_train.py "$language" \
                --model_name "$model_name" \
                --epochs "$EPOCHS" \
                --batch_size "$batch_size" \
                --lr "$learning_rate" \
                --strategy "$strategy" \
                2>&1 | tee "$log_file"
}


for vocab in "${vocabs[@]}"; do
  for tokenizer in "${TOKENIZERS[@]}"; do
    for language in "${languages[@]}"; do
      for experiment in  "${experiments[@]}"; do
        for size in  "${sizes[@]}"; do
      model_id="gpt2_${size}_${language^^}_${tokenizer}_${vocab}_${experiment}_42"
      BOUNDARY_FILE="logs/search_${model_id}_${SEED}.tsv"

      echo "Running ${model_id}"
      python -u search.py "$DATA_ROOT" "$model_id"


      [[ -f "$BOUNDARY_FILE" ]] || { echo "ERROR: $BOUNDARY_FILE not found"; exit 1; }

      n=0
      while IFS=$'\t' read -r c_lang c_tok c_vocab c_strat c_lr c_bs; do
          [[ "${c_lang,,}" == "$language" && "$c_tok" == "$tokenizer" && "$c_vocab" == "$vocab" ]] || continue
          n=$((n+1))
          run_one_experiment "${c_lang,,}" "$c_tok" "$c_strat" "$c_lr" "$c_bs" "$c_vocab" "$size" "$experiment" < /dev/null
      done < <(tail -n +2 "$BOUNDARY_FILE" | tr -d '\r')
      echo "${model_id}: ran ${n} candidates"

    done
    done
    done
  done
done

