#!/usr/bin/env bash
set -euo pipefail

EPOCHS=30
seed=42
folders=(0 1 2 3 4)
languages=('eng_latn' 'zho_hans' 'tur_latn' 'pol_latn' 'fin_latn')
#languages=('kor_hang' 'rus_cyrl' 'fra_latn' 'deu_latn' 'arb_arab')

declare -A language_name=(
    [eng_latn]=en
    [zho_hans]=zh
    [tur_latn]=tr
    [pol_latn]=pl
    [fin_latn]=fi
    [kor_hang]=ko
    [rus_cyrl]=ru
    [fra_latn]=fr
    [deu_latn]=de
    [arb_arab]=ar
)

LEARNING_RATES=("1e-5" "2e-5" "5e-5")
BATCH_SIZES=(8 16 32)

mkdir -p logs/runs
for language in "${languages[@]}"; do
    lang_name="${language_name[$language]}"
    for lr in "${LEARNING_RATES[@]}"; do
        for batch_size in "${BATCH_SIZES[@]}"; do
          for fold in "${folders[@]}"; do
            MODEL_NAME="goldfish-models/${language}_1000mb"
            run_id="${language}_lr${lr}_bs${batch_size}"

            echo "Running ${run_id}"

            python -u model_train.py "$lang_name" \
            --folder "$fold" --model_name "$MODEL_NAME" --epochs "$EPOCHS" \
            --batch_size "$batch_size" --lr "$lr" --seed "$seed" \
            > "logs/runs/${run_id}.log" 2>&1 \
            || echo "FAILED ${run_id}" >> logs/runs/failed.txt
            done
        done
      done
  done

