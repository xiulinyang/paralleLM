#!/usr/bin/env bash

set -euo pipefail

if (($# == 0)); then
    echo "Usage: $0 <language1> [language2 ...]"
    exit 1
fi

LANGUAGES=("$@")

TOKENIZERS=("bpe")
STRATEGIES=("partial" "full" "linear")

EPOCHS=30
DATA_ROOT="sib-200"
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


BOUNDARY_FILE="${LOG_ROOT}/boundary_candidates.tsv"


# ============================================================
# Read existing grid-search results
# ============================================================

python - \
    "$DATA_ROOT" \
    "$BOUNDARY_FILE" \
    "${LANGUAGES[@]}" \
    -- \
    "${TOKENIZERS[@]}" \
    -- \
    "${STRATEGIES[@]}" <<'PY'

import csv
import re
import sys
from pathlib import Path
from glob import glob
import numpy as np
import pandas as pd


data_root = Path(sys.argv[1])
output_file = Path(sys.argv[2])

args = sys.argv[3:]

separator_1 = args.index("--")
separator_2 = args.index("--", separator_1 + 1)

languages = {
    x.upper()
    for x in args[:separator_1]
}

tokenizers = {
    x.lower()
    for x in args[separator_1 + 1:separator_2]
}

strategies = {
    x.lower()
    for x in args[separator_2 + 1:]
}


initial_learning_rates = np.array(
    [1e-5, 2e-5, 5e-5],
    dtype=float,
)

initial_batch_sizes = {8, 16, 32}

extra_low_learning_rates = [5e-6, 8e-6]
extra_high_learning_rates = [1e-4, 2e-4]

extra_low_batch_sizes = [4]
extra_high_batch_sizes = [64]


all_data = []

csv_files = sorted(
    glob("logs/training_log_*.csv")
)

if not csv_files:
    raise FileNotFoundError(
        f"No training_log_*.csv found under {data_root}"
    )


for csv_file in csv_files:

    match = re.search(
        r"training_log_gpt2_small_[A-Za-z]+_([^_]+)_",
        csv_file,
    )

    if not match:
        continue

    tokenizer = match.group(1).lower()

    if tokenizer not in tokenizers:
        continue

    try:
        data = pd.read_csv(
            csv_file,
            on_bad_lines="skip",
        )
    except Exception as error:
        print(f"Skipping {csv_file}: {error}")
        continue

    required_columns = {
        "language",
        "strategy",
        "val_accuracy",
        "batch_size",
        "learning_rate",
    }

    if not required_columns.issubset(
        data.columns
    ):
        continue

    data["tokenizer"] = tokenizer

    data["language"] = (
        data["language"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    data["strategy"] = (
        data["strategy"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    data["val_accuracy"] = pd.to_numeric(
        data["val_accuracy"],
        errors="coerce",
    )

    data["batch_size"] = pd.to_numeric(
        data["batch_size"],
        errors="coerce",
    )

    data["learning_rate"] = pd.to_numeric(
        data["learning_rate"],
        errors="coerce",
    )

    data = data[
        data["language"].isin(languages)
        & data["strategy"].isin(strategies)
    ]

    data = data.dropna(
        subset=[
            "language",
            "strategy",
            "val_accuracy",
            "batch_size",
            "learning_rate",
        ]
    )

    all_data.append(data)


if not all_data:
    raise ValueError(
        "No valid training results were found."
    )


df = pd.concat(
    all_data,
    ignore_index=True,
)



learning_rate_mask = df[
    "learning_rate"
].apply(
    lambda x: np.any(
        np.isclose(
            x,
            initial_learning_rates,
        )
    )
)

batch_size_mask = df[
    "batch_size"
].isin(
    initial_batch_sizes
)

df = df[
    learning_rate_mask
    & batch_size_mask
]


if df.empty:
    raise ValueError(
        "No results from the initial grid were found."
    )


config_columns = [
    "language",
    "tokenizer",
    "strategy",
    "batch_size",
    "learning_rate",
]

config_best = (
    df.groupby(config_columns)["val_accuracy"]
    .max()
    .reset_index(name="best_accuracy")
)


best_indices = (
    config_best.groupby(
        [
            "language",
            "tokenizer",
            "strategy",
        ]
    )["best_accuracy"]
    .idxmax()
)

best_df = (
    config_best.loc[best_indices]
    .reset_index(drop=True)
)


min_lr = initial_learning_rates.min()
max_lr = initial_learning_rates.max()
min_bs = min(initial_batch_sizes)
max_bs = max(initial_batch_sizes)


candidate_rows = []
seen = set()


for _, row in best_df.iterrows():

    language = row["language"]
    tokenizer = row["tokenizer"]
    strategy = row["strategy"]

    best_lr = float(row["learning_rate"])
    best_bs = int(row["batch_size"])

    is_low_lr = np.isclose(best_lr, min_lr)
    is_high_lr = np.isclose(best_lr, max_lr)

    is_low_bs = best_bs == min_bs
    is_high_bs = best_bs == max_bs

    if not (
        is_low_lr
        or is_high_lr
        or is_low_bs
        or is_high_bs
    ):
        continue

    learning_rates = [best_lr]
    batch_sizes = [best_bs]

    if is_low_lr:
        learning_rates.extend(
            extra_low_learning_rates
        )

    if is_high_lr:
        learning_rates.extend(
            extra_high_learning_rates
        )

    if is_low_bs:
        batch_sizes.extend(
            extra_low_batch_sizes
        )

    if is_high_bs:
        batch_sizes.extend(
            extra_high_batch_sizes
        )

    for learning_rate in learning_rates:
        for batch_size in batch_sizes:

            if (
                np.isclose(
                    learning_rate,
                    best_lr,
                )
                and batch_size == best_bs
            ):
                continue

            key = (
                language,
                tokenizer,
                strategy,
                round(
                    float(learning_rate),
                    12,
                ),
                int(batch_size),
            )

            if key in seen:
                continue

            seen.add(key)

            candidate_rows.append(
                {
                    "language": language,
                    "tokenizer": tokenizer,
                    "strategy": strategy,
                    "learning_rate": (
                        f"{learning_rate:.12g}"
                    ),
                    "batch_size": batch_size,
                }
            )


with output_file.open(
    "w",
    newline="",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "language",
            "tokenizer",
            "strategy",
            "learning_rate",
            "batch_size",
        ],
        delimiter="\t",
    )

    writer.writeheader()
    writer.writerows(candidate_rows)


print(
    f"Found {len(candidate_rows)} "
    f"additional candidates."
)

print(
    f"Saved to: {output_file}"
)

PY




# ============================================================
# Run only additional boundary experiments
# ============================================================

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
