#!/usr/bin/env bash
# SIB-200: run seeds for every model in a merged best_*.csv (from vis_search_models.py).
# Each row gives model, language, group, best_lr, best_bs; models without a best combo are skipped.
set -uo pipefail

SEEDS=(1 2 3 4 5)
GPUS=( 1 2 3 4 5)
EPOCHS=30
STRATEGY="full"
BEST_CSV="figs-control/best_models_bs_full.csv"
LANGS=()            # empty = all languages in the csv;  e.g. LANGS=(EN KO RU)
MODEL_GROUPS=()     # empty = all groups;  e.g. MODEL_GROUPS=(parallel10-bs) or (bpe superbpe unigram)
DRY_RUN=${DRY_RUN:-0}                             # DRY_RUN=1 bash run_seeds_sib.sh -> print commands only

LOG_DIR="logs/seeds-control"
mkdir -p "$LOG_DIR"
[[ -f "$BEST_CSV" ]] || { echo "[ERROR] missing ${BEST_CSV}" >&2; exit 1; }

in_list() {   # in_list value item1 item2 ...  (empty list = everything matches)
  local x=$1; shift
  (( $# == 0 )) && return 0
  local y; for y in "$@"; do [[ "$x" == "$y" ]] && return 0; done
  return 1
}

# one job per csv row: "model language group lr bs"
JOBS=()
while read -r model lang group lr bs; do
  in_list "$lang" "${LANGS[@]}" || continue
  in_list "$group" "${MODEL_GROUPS[@]}" || continue
  JOBS+=("$model $lang $group $lr $bs")
done < <(awk -F',' '
  NR==1 { for (i=1;i<=NF;i++) c[$i]=i; next }
  $c["best_lr"] != "" && $c["best_bs"] != "" {
    print $c["model"], $c["language"], $c["group"], $c["best_lr"], int($c["best_bs"]) }
' "$BEST_CSV")

echo "${#JOBS[@]} models x ${#SEEDS[@]} seeds"
(( ${#JOBS[@]} > 0 )) || exit 1

run_seed() {
  local SEED=$1 GPU=$2 job model lang group lr bs run_id
  for job in "${JOBS[@]}"; do
    read -r model lang group lr bs <<< "$job"
    run_id="${model}_${STRATEGY}_lr${lr}_bs${bs}_seed${SEED}"
    echo "[GPU ${GPU}] ${run_id}"
    cmd=(python -u model_train.py "${lang,,}"
         --model_name "parallelm/${model}" --epoch "$EPOCHS"
         --batch_size "$bs" --learning_rate "$lr"
         --fine_tuning_strategy "$STRATEGY" --seed "$SEED")
    if (( DRY_RUN )); then
      echo "  CUDA_VISIBLE_DEVICES=$GPU ${cmd[*]}"; continue
    fi
    CUDA_VISIBLE_DEVICES=$GPU "${cmd[@]}" > "${LOG_DIR}/${run_id}.log" 2>&1 \
      || echo "FAILED ${run_id}" >> "${LOG_DIR}/failed.txt"
  done
}

for i in "${!SEEDS[@]}"; do
  run_seed "${SEEDS[$i]}" "${GPUS[$i]}" &
done
wait
echo "All seeds done."
