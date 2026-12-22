
import json
from pathlib import Path

from datasets import load_dataset, get_dataset_config_names
from huggingface_hub import HfApi


GOLDFISH_AUTHOR = "goldfish-models"
FLORES_REPO = "openlanguagedata/flores_plus"

OUTPUT_DIR = Path("flores_plus_goldfish")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Goldfish -> FLORES+ language code differences
LANG_ALIASES = {
    "zho_hans": "cmn_hans",
    "zho_hant": "cmn_hant",
}


def main():
    # 1. Get Goldfish 5MB languages
    # Public models do not require authentication
    public_api = HfApi(token=False)

    goldfish_langs = set()

    for model in public_api.list_models(
        author=GOLDFISH_AUTHOR
    ):
        model_name = model.id.split("/")[-1].lower()

        if model_name.endswith("_5mb"):
            lang = model_name.removesuffix("_5mb")
            goldfish_langs.add(lang)

    print(f"Goldfish languages: {len(goldfish_langs)}")

    # 2. Get FLORES+ configurations
    # Requires Hugging Face login and dataset access
    api = HfApi()
    revision = api.dataset_info(FLORES_REPO).sha

    flores_configs = get_dataset_config_names(
        FLORES_REPO,
        revision=revision,
    )

    flores_map = {
        config.lower(): config
        for config in flores_configs
    }

    print(f"FLORES+ configs: {len(flores_configs)}")
    print(f"FLORES+ revision: {revision}")

    # 3. Find overlapping languages
    common_langs = {}

    for lang in sorted(goldfish_langs):
        flores_lang = LANG_ALIASES.get(lang, lang)

        if flores_lang in flores_map:
            common_langs[lang] = flores_map[flores_lang]

    print(f"Overlapping languages: {len(common_langs)}")

    for lang, config in common_langs.items():
        print(f"  {lang} -> {config}")

    # Save language mapping and dataset revision
    metadata = {
        "goldfish_author": GOLDFISH_AUTHOR,
        "flores_repo": FLORES_REPO,
        "flores_revision": revision,
        "language_mapping": common_langs,
    }

    with open(
        OUTPUT_DIR / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # 4. Download overlapping languages
    failed = []

    for lang, config in common_langs.items():
        print(f"\nDownloading {lang} ({config})...")

        try:
            dataset = load_dataset(
                FLORES_REPO,
                config,
                revision=revision,
            )

            for split, ds in dataset.items():
                # Save JSONL
                jsonl_path = (
                    OUTPUT_DIR / f"{lang}_{split}.jsonl"
                )

                ds.to_json(
                    str(jsonl_path),
                    force_ascii=False,
                )

                # Save TXT: one sentence per line
                txt_path = (
                    OUTPUT_DIR / f"{lang}_{split}.txt"
                )

                with open(
                    txt_path,
                    "w",
                    encoding="utf-8",
                ) as f:
                    for example in ds:
                        sentence = example["text"]
                        sentence = sentence.replace(
                            "\r", " "
                        ).replace("\n", " ")

                        f.write(sentence + "\n")

                print(
                    f"Saved {lang}_{split}: "
                    f"{len(ds)} sentences"
                )

        except Exception as e:
            print(f"Failed {lang}: {e}")
            failed.append(lang)

    # 5. Summary
    print("\n===== Summary =====")
    print(f"Total overlapping: {len(common_langs)}")
    print(f"Failed: {len(failed)}")
    print(f"Output directory: {OUTPUT_DIR}")

    if failed:
        print("Failed languages:", failed)


if __name__ == "__main__":
    main()
