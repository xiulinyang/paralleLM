from glob import glob
import torch
import os
from pathlib import Path
import csv
import pandas as pd
from minicons import scorer
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast
from huggingface_hub import HfApi

GOLDFISH_AUTHOR = "goldfish-models"
HF_REPO = "goldfish-models"
DATA_DIR = "flores_plus_goldfish"
model_group='1000mb'
BATCH_SIZE=32

def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)

def test_file_of(eval_data,la):
    if eval_data == "flores":
        return f"{DATA_DIR}/flores_filtered/{la}.txt"
    if eval_data=='flores_plus':
        return f"{DATA_DIR}/flores_plus/{la}_devtest.txt"
    if eval_data == "pud":
        return f"{DATA_DIR}/pud_filtered/{la}.txt"
    raise ValueError(eval_data)


def sentence_ids(text):
    return tokenizer(text, add_special_tokens=False).input_ids

languages = glob(f"{DATA_DIR}/*_devtest.txt")
public_api = HfApi(token=False)
goldfish_langs = set()

for model in public_api.list_models(
    author=GOLDFISH_AUTHOR
):
    model_name = model.id.split("/")[-1].lower()

    if model_name.endswith(f"_{model_group}"):
        lang = model_name.removesuffix(f"_{model_group}")
        data_path = Path(DATA_DIR) / f"{lang}_devtest.txt"
        if not data_path.exists():
            print(f"Skipping {lang}: no FLORES+ data")
            continue
        test_texts = Path(data_path).read_text(encoding="utf-8").strip().split("\n")
        model_name = f'{lang}_{model_group}'
        model_path = f"{HF_REPO}/{model_name}"
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
        assert cls_id is not None, "no [CLS]/BOS token"
        directory=f"nll_goldfish_all"
        os.makedirs(directory, exist_ok=True)
        ppl_df = pd.DataFrame({"Sentences": test_texts})
        texts = ppl_df["Sentences"].tolist()
        ilm_model = scorer.IncrementalLMScorer(model_path, device="cuda", tokenizer=tokenizer)
        nll, n_tok = [], []
        for i in tqdm(range(0, len(texts), BATCH_SIZE)):
            ids = [[cls_id] + sentence_ids(t) for t in texts[i:i + BATCH_SIZE]]
            n_tok.extend(len(x) - 1 for x in ids)
            enc = tokenizer.pad({"input_ids": ids}, return_tensors="pt")
            enc.pop("token_type_ids", None)

            nll.extend(ilm_model.sequence_score(enc, reduction=lambda x: -x.sum(0).item()))
        assert len(nll) == len(ppl_df)
        assert len(test_texts) == 1012
        ppl_df[f"best"] = nll
        ppl_df["n_tokens"] = n_tok
        nll_mean = sum(nll)/len(nll)
        sum_tok = sum(n_tok)
        print(nll_mean)
        row={'model_name': model_name, 'nll': nll_mean, 'n_tokens': sum_tok}
        append_csv(f'{directory}/results_flores_plus_goldfish_{model_group}.csv', row)
        del ilm_model
        torch.cuda.empty_cache()

