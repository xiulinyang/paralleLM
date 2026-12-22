#!/usr/bin/env bash
# Goldfish 1000mb, UD POS: best (lr, bs) per language from the HP search, 5 seeds x 5 folds.
# One seed per GPU; on each GPU the languages and folds run one after another.
#   bash run_goldfish_ud_seeds.sh
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

SEEDS=(1 2 3 4 5)
GPUS=(3 4 5 6 7)                 # GPUS[i] runs SEEDS[i]
EPOCHS=30
languages=('de' 'fi' 'fr' 'pl' 'tr')
#languages=('ko' 'ru' 'zh' 'en' 'ar')
folds=(0 1 2 3 4)
BEST_CSV="figs/best_all_languages.csv"   # Goldfish UD HP search (vis_goldfish_ud.py)

declare -A goldfish_code=(
    [en]=eng_latn [zh]=zho_hans [tr]=tur_latn [pl]=pol_latn [fi]=fin_latn
    [ko]=kor_hang [ru]=rus_cyrl [fr]=fra_latn [de]=deu_latn [ar]=arb_arab
)

[[ -f "$BEST_CSV" ]] || { echo "missing ${BEST_CSV}"; exit 1; }
[[ ${#SEEDS[@]} -le ${#GPUS[@]} ]] || { echo "need one GPU per seed"; exit 1; }
mkdir -p logs/seeds

best_hp() {   # language (en) -> "lr bs" from the best csv
  awk -F',' -v lang="${1^^}" '
    NR==1 { for (i=1;i<=NF;i++) col[$i]=i; next }
    $col["language"]==lang { print $col["best_lr"], $col["best_bs"]; exit }' "$BEST_CSV"
}

run_seed() {
  local SEED=$1 GPU=$2
  for language in "${languages[@]}"; do
    local code="${goldfish_code[$language]:-}"
    [[ -n "$code" ]] || { echo "[WARN] unknown language ${language}" >&2; continue; }
    local lr="" batch_size=""
    read -r lr batch_size < <(best_hp "$language") || true
    [[ -n "$lr" && -n "$batch_size" ]] || { echo "[WARN] ${language} not in ${BEST_CSV}" >&2; continue; }

    local MODEL_NAME="goldfish-models/${code}_1000mb"
    for fold in "${folds[@]}"; do
      local run_id="${code}_1000mb_lr${lr}_bs${batch_size}_fold${fold}_seed${SEED}"
      echo "[GPU ${GPU}] $(date +%H:%M:%S) ${run_id}"
      CUDA_VISIBLE_DEVICES=$GPU python -u model_train.py "$language" \
        --folder "$fold" --model_name "$MODEL_NAME" --epochs "$EPOCHS" \
        --batch_size "$batch_size" --lr "$lr" --seed "$SEED" \
        > "logs/seeds/${run_id}.log" 2>&1 \
        || echo "FAILED ${run_id}" >> logs/seeds/failed.txt
    done
  done
}

for i in "${!SEEDS[@]}"; do
  run_seed "${SEEDS[$i]}" "${GPUS[$i]}" &
done
wait
echo "All seeds done."