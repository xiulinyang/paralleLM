import torch
import os
from pathlib import Path
import csv
import pandas as pd
from minicons import scorer
from tqdm import tqdm
from transformers import PreTrainedTokenizerFast


HF_REPO = "goldfish-models"
DATA_DIR = "data"
languages = ['eng_latn','zho_hans','tur_latn','pol_latn' ,'fin_latn', 'kor_hang', 'rus_cyrl', 'fra_latn', 'deu_latn', 'arb_arab']
eval_data='flores_plus'
BATCH_SIZE = 8
BLOCK = 512

language_name = {
    "eng_latn": "en",
    "zho_hans": "zh",
    "tur_latn": "tr",
    "pol_latn": "pl",
    "fin_latn": "fi",
    "kor_hang": "ko",
    "rus_cyrl": "ru",
    "fra_latn": "fr",
    "deu_latn": "de",
    "arb_arab": "ar",
}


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
        return f"{DATA_DIR}/flores_plus_filtered/{la}.txt"
    if eval_data == "pud":
        return f"{DATA_DIR}/pud_filtered/{la}.txt"
    raise ValueError(eval_data)


def sentence_ids(text):
    return tokenizer(text, add_special_tokens=False).input_ids


for lang in languages:

    directory = f"nll_results_goldfish_{eval_data}"
    os.makedirs(directory, exist_ok=True)
    model_name= f'{lang}_1000mb'

    model_path = f"{HF_REPO}/{model_name}"
    lang_code = language_name[lang].upper()
    test_texts = Path(test_file_of(eval_data, lang_code)).read_text(encoding="utf-8").strip().split("\n")

    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    assert cls_id is not None, "no [CLS]/BOS token"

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
    ppl_df[f"best"] = nll
    ppl_df["n_tokens"] = n_tok
    nll_mean = sum(nll)/len(nll)
    sum_tok = sum(n_tok)
    print()
    row={'model_name': model_name, 'nll': nll_mean, 'n_tokens': sum_tok}
    append_csv(f'{directory}/results_{eval_data}.csv', row)
    del ilm_model
    torch.cuda.empty_cache()

    file = f"{directory}/{model_name}.csv"
    print(f"Writing results to CSV: {file}")
    ppl_df.to_csv(file, index=False)
