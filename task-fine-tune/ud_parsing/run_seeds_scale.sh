#!/usr/bin/env bash
set -uo pipefail

SEEDS=(1 2 3 4 5)
TOKENIZER=('superbpe' 'bpe' 'unigram')
EPOCHS=30

#languages=('ko' 'ru' 'zh' 'en' 'ar')
languages=('en' 'zh' 'ar')
vocabs=(32768 65536)
folds=(0 1 2 3 4)
STRATEGIES=('full')
BEST_DIR="figs-scale"
GPUS=(2 3 4 5 6)
sizes=('small' 'medium')
experiments=('parallel3-100' 'parallel3')

mkdir -p logs/seeds

run_seed() {
  local SEED=$1
  local GPU=$2
  for vocab in "${vocabs[@]}"; do
    for tokenizer in "${TOKENIZER[@]}"; do
      for STRATEGY in "${STRATEGIES[@]}"; do
        for size in "${sizes[@]}"; do
          for exp in "${experiments[@]}"; do
        local best_csv="${BEST_DIR}/best_${size}_${tokenizer}_${vocab}_${exp}.csv"
        [[ -f "$best_csv" ]] || { echo "[WARN] missing ${best_csv}" >&2; continue; }

        for language in "${languages[@]}"; do
          for fold in "${folds[@]}"; do
          local lr="" batch_size=""
          read -r lr batch_size < <(
            awk -F',' -v lang="${language^^}" '
              NR==1 { for (i=1;i<=NF;i++) col[$i]=i; next }
              $col["language"]==lang { print $col["best_lr"], $col["best_bs"]; exit }
            ' "$best_csv"
          ) || true
          [[ -n "$lr" && -n "$batch_size" ]] || { echo "[WARN] ${language} not in ${best_csv}" >&2; continue; }

          local MODEL_NAME="parallelm/gpt2_${size}_${language^^}_${tokenizer}_${vocab}_${exp}_42"
          local run_id="${language}_${size}_${exp}_${tokenizer}_${vocab}_${STRATEGY}_lr${lr}_bs${batch_size}_seed${SEED}"
          echo "[GPU ${GPU}] Running ${run_id}"

          CUDA_VISIBLE_DEVICES=$GPU python -u model_train.py "$language" \
            --folder "$fold" --model_name "$MODEL_NAME" --epochs "$EPOCHS" \
            --batch_size "$batch_size" --lr "$lr" --seed "$SEED" \
            > "logs/runs/${run_id}.log" 2>&1 \
          || echo "FAILED ${run_id}" >> logs/runs/failed.txt


#          local run_id2="${language}_${tokenizer}_${vocab}_${STRATEGY}_lr${lr}_bs${batch_size}_seed${SEED}_random"
#          CUDA_VISIBLE_DEVICES=$GPU python -u model_train.py "$language" \
#                --model_name "$MODEL_NAME" \
#                --epochs "$EPOCHS" \
#                --batch_size "$batch_size" \
#                --lr "$lr" \
#                --strategy "$STRATEGY" \
#                --seed "$SEED" \
#                --random_init \
#            > "logs/seeds/${run_id2}.log" 2>&1 \
#            || echo "[FAIL] ${run_id2}" >&2
        done
      done
    done
    done
  done
  done
  done
}

for i in "${!SEEDS[@]}"; do
  run_seed "${SEEDS[$i]}" "${GPUS[$i]}" &
done
wait
echo "All seeds done."
