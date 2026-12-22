#!/usr/bin/env bash
GPUS=(3 4 5 6 7)
i=0
for vocab in 32768; do
  for fold in 0 1 2 3 4; do
    gpu=${GPUS[$((i % ${#GPUS[@]}))]}
    CUDA_VISIBLE_DEVICES=$gpu nohup bash run_grid.sh "$vocab" "$fold" \
        > "logs/launch_v${vocab}_f${fold}.out" 2>&1 &
    echo "GPU $gpu: vocab $vocab fold $fold"
    i=$((i + 1))
  done
done
wait
