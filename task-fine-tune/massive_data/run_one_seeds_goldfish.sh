#!/usr/bin/env bash
set -uo pipefail

SEEDS=(1 2 3 4 5)
GPUS=(0 1 0 1 0)
EPOCHS=30
STRATEGY="full"
BEST_CSV="figs_goldfish/best_all_languages.csv"
languages=('eng_latn' 'zho_hans' 'tur_latn' 'pol_latn' 'fin_latn' 'kor_hang' 'rus_cyrl' 'fra_latn' 'deu_latn' 'arb_arab')
declare -A language_name=(
    [eng_latn]=en [zho_hans]=zh [tur_latn]=tr [pol_latn]=pl [fin_latn]=fi
    [kor_hang]=ko [rus_cyrl]=ru [fra_latn]=fr [deu_latn]=de [arb_arab]=ar
)

[[ -f "$BEST_CSV" ]] || { echo "missing ${BEST_CSV}"; exit 1; }
[[ ${#SEEDS[@]} -le ${#GPUS[@]} ]] || { echo "need one GPU per seed"; exit 1; }
mkdir -p logs/seeds

run_seed() {
  local SEED=$1 GPU=$2
  for language in "${languages[@]}"; do
    local lang_name="${language_name[$language]}"
    local lr="" batch_size=""
    read -r lr batch_size < <(
      awk -F',' -v lang="${lang_name^^}" '
        NR==1 { for (i=1;i<=NF;i++) col[$i]=i; next }
        $col["language"]==lang { print $col["best_lr"], $col["best_bs"]; exit }
      ' "$BEST_CSV"
    ) || true
    [[ -n "$lr" && -n "$batch_size" ]] || { echo "[WARN] ${lang_name} not in ${BEST_CSV}" >&2; continue; }

    local MODEL_NAME="goldfish-models/${language}_1000mb"
    local run_id="${language}_goldfish_${STRATEGY}_lr${lr}_bs${batch_size}_seed${SEED}"
    echo "[GPU ${GPU}] $(date +%H:%M:%S) start ${run_id}"
    CUDA_VISIBLE_DEVICES=$GPU python -u model_train.py "$lang_name" \
      --model_name "$MODEL_NAME" \
      --epoch "$EPOCHS" \
      --batch_size "$batch_size" \
      --learning_rate "$lr" \
      --fine_tuning_strategy "$STRATEGY" \
      --seed "$SEED" \
      > "logs/seeds/${run_id}.log" 2>&1 \
      || echo "[FAIL] ${run_id}" >&2
  done
}

for i in "${!SEEDS[@]}"; do
  run_seed "${SEEDS[$i]}" "${GPUS[$i]}" &
done
wait
echo "All seeds done."
