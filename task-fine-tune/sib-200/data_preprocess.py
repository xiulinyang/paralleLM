from pathlib import Path
import json

from datasets import load_dataset

OUTPUT_DIR = Path("data_sib200")


LANGUAGES = {
    "ar": "arb_Arab",
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "tr": "tur_Latn",
    "ru": "rus_Cyrl",
    "pl": "pol_Latn",
    "fi": "fin_Latn",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "de": "deu_Latn",
}

LABEL_NAMES = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]

CATEGORY_TO_ID = {
    category: index
    for index, category in enumerate(LABEL_NAMES)
}


def save_labels(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                str(index): category
                for index, category in enumerate(LABEL_NAMES)
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


def download_language(language, config_name):
    print(f"Downloading {language}: {config_name}", flush=True)

    dataset = load_dataset(
        "Davlan/sib200",
        name=config_name,
    )

    language_dir = OUTPUT_DIR / language
    language_dir.mkdir(parents=True, exist_ok=True)

    save_labels(language_dir)

    for split in ["train", "validation", "test"]:
        output_file = language_dir / f"{split}.jsonl"

        print(f"Saving {language}/{split} -> {output_file}", flush=True)

        with open(output_file, "w", encoding="utf-8") as f:
            for row in dataset[split]:
                text = row["text"]
                category = row["category"]

                if category not in CATEGORY_TO_ID:
                    raise ValueError(
                        f"Unknown category {category!r} "
                        f"in language {language}, split {split}"
                    )

                label_id = CATEGORY_TO_ID[category]

                converted_row = {

                    "text": text,
                    "label_id": label_id,

                    "category": category,
                    "index_id": int(row["index_id"]),
                }

                f.write(
                    json.dumps(
                        converted_row,
                        ensure_ascii=False,
                    ) + "\n"
                )

        print(
            f"Saved {len(dataset[split])} examples "
            f"to {output_file}",
            flush=True,
        )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for language, config_name in LANGUAGES.items():
        language_dir = OUTPUT_DIR / language

        try:
            download_language(language, config_name)
        except Exception as error:
            print(
                f"Failed to download {language}: {error}",
                flush=True,
            )
            raise

    print("All languages downloaded successfully.", flush=True)


if __name__ == "__main__":
    main()