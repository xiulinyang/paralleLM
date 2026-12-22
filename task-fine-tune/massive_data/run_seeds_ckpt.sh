#!/usr/bin/env bash
# SIB-200 classification: fine-tune every pretraining checkpoint of the best model per language.
# One process per seed (one GPU each); the python script loops over the checkpoints in REVISIONS.
# No folds (SIB-200 has fixed train/validation/test splits). Note the different argument names.
set -uo pipefail

SEEDS=(5)
GPUS=(5)
EPOCHS=30
STRATEGY="full"
BEST_DIR="figs"
SCRIPT="model_train_ckpt.py"
LOG_DIR="logs/ckpt"

# best model per language: language tokenizer vocab
COMBOS=(
  #"fr unigram 8192"
 "en unigram 81920"
 # "de unigram 8192"
 # "ru superbpe 8192"
  #"en unigram 32768"
  #"de unigram 8192"
  #"ru superbpe 8192"
  #"pl unigram 8192"
  #"zh unigram 8192"
  #"fi unigram 8192"
  #"ko unigram 32768"
  #"tr unigram 32768"
  #"ar unigram 32768"
)

# pretraining checkpoints = Hub revisions (branch/tag names) -- use the names you saved them under
REVISIONS=(checkpoint-1 checkpoint-2 checkpoint-3 checkpoint-4 checkpoint-5 checkpoint-6 checkpoint-7 checkpoint-8 checkpoint-9 checkpoint-10)

mkdir -p "${LOG_DIR}/runs"

run_seed() {
  local SEED=$1 GPU=$2
  for combo in "${COMBOS[@]}"; do
    local language tokenizer vocab
    read -r language tokenizer vocab <<< "$combo"

    local best_csv="${BEST_DIR}/best_${tokenizer}_${vocab}_${STRATEGY}.csv"
    [[ -f "$best_csv" ]] || { echo "[WARN] missing ${best_csv}" >&2; continue; }
    local lr="" batch_size=""
    read -r lr batch_size < <(
      awk -F',' -v lang="${language^^}" '
        NR==1 { for (i=1;i<=NF;i++) col[$i]=i; next }
        $col["language"]==lang { print $col["best_lr"], $col["best_bs"]; exit }
      ' "$best_csv"
    ) || true
    [[ -n "$lr" && -n "$batch_size" ]] || { echo "[WARN] ${language} not in ${best_csv}" >&2; continue; }

    local MODEL_NAME="parallelm/gpt2_small_${language^^}_${tokenizer}_${vocab}_parallel10_42"
    local run_id="${language}_${tokenizer}_${vocab}_${STRATEGY}_lr${lr}_bs${batch_size}_seed${SEED}"
    echo "[GPU ${GPU}] Running ${run_id} (${#REVISIONS[@]} checkpoints)"
    CUDA_VISIBLE_DEVICES=$GPU python -u "$SCRIPT" "$language" \
      -m "$MODEL_NAME" -e "$EPOCHS" -b "$batch_size" -l "$lr" -f "$STRATEGY" -s "$SEED" \
      --revisions "${REVISIONS[@]}" \
      > "${LOG_DIR}/runs/${run_id}.log" 2>&1 \
    || echo "FAILED ${run_id}" >> "${LOG_DIR}/runs/failed.txt"
  done
}

for i in "${!SEEDS[@]}"; do
  run_seed "${SEEDS[$i]}" "${GPUS[$i]}" &
done
wait
echo "All seeds done."
